"""Independent double-real numerical oracle using direct partition re-summation.

Preprocessing, feature IDs, random schedules, and node storage are shared control
contracts. Split statistics, objective scores, leaf values and prediction routing
are independently evaluated here. This deliberately slow oracle is for correctness.
"""
import numpy as np
from scipy.special import expit, logsumexp
from .native_tree import NativeOPNsTree, NativeOPNsNode
from .native_forest import NativeOPNsRandomForestClassifier
from .native_boost import NativeOPNsGBDTClassifier


def values(candidate, Z):
    if candidate.kind == "axis":
        col = Z[:, candidate.feature_indices[0]]
        return np.column_stack((col, col))
    j,k = candidate.feature_indices
    return np.column_stack((-Z[:,j]-Z[:,k], Z[:,j]-Z[:,k]))


def thresholds(column, active):
    unique = np.unique(column[active])
    for a,b in zip(unique[:-1], unique[1:]):
        mid = a / 2 + b / 2
        yield float(mid if a <= mid < b else a)


def prefer(score, cid, theta, best):
    if best is None or score > best[0] + 1e-12:
        return True
    if best[0] > score + 1e-12:
        return False
    return (cid, theta[0], theta[1]) < (best[1], best[2][0], best[2][1])


class RealEquivalentTree(NativeOPNsTree):
    def _build_rf_node(self, Z_scaled, y, effective_weights, feature_bank, M_node, W_root, depth, rng):
        if self.tree_method != "exact":
            raise NotImplementedError("independent numerical oracle currently covers exact")
        node_id=self.node_counter_; self.node_counter_+=1
        counts=np.array([np.bincount(y[M_node[:,ch]>0], weights=effective_weights[M_node[:,ch]>0], minlength=self.n_classes_) for ch in range(2)]).T
        mass=counts.sum(axis=0); proba=counts/mass; impurity=1-(proba*proba).sum(axis=0)
        leaf=NativeOPNsNode(node_id,depth,True,leaf_probs=proba)
        if (self.max_depth is not None and depth >= self.max_depth) or np.any(mass < 2*self.min_samples_leaf) or np.all(impurity<=0):
            return leaf
        best=None
        for cand in self._sample_node_candidates(feature_bank,rng):
            V=values(cand,Z_scaled); chosen=[]
            for ch in range(2):
                active=M_node[:,ch]>0; channel_best=None
                for threshold in thresholds(V[:,ch],active):
                    self.search_counters_['threshold_evaluations'] += 1
                    left=active & (V[:,ch]<=threshold); right=active & ~left
                    cl=np.bincount(y[left],weights=effective_weights[left],minlength=self.n_classes_)
                    cr=np.bincount(y[right],weights=effective_weights[right],minlength=self.n_classes_)
                    wl,wr=cl.sum(),cr.sum()
                    if min(wl,wr)<self.min_samples_leaf: continue
                    il=max(0.,1-np.sum((cl/wl)**2)); ir=max(0.,1-np.sum((cr/wr)**2))
                    gain=(mass[ch]*max(0.,impurity[ch])-wl*il-wr*ir)/W_root[ch]
                    if channel_best is None or gain > channel_best[0] + 1e-12:
                        channel_best=(gain,threshold)
                chosen.append(channel_best)
            if any(x is None for x in chosen): continue
            gain=(chosen[0][0]+chosen[1][0])/2; theta=[chosen[0][1],chosen[1][1]]
            if gain > 0 and prefer(gain,cand.candidate_id,theta,best):
                best=(gain,cand.candidate_id,theta,V)
        if best is None: return leaf
        _,cid,theta,V=best; left=M_node*(V<=theta); right=M_node-left
        node=NativeOPNsNode(node_id,depth,False,cid,*theta)
        node.left_child=self._build_rf_node(Z_scaled,y,effective_weights,feature_bank,left,W_root,depth+1,rng)
        node.right_child=self._build_rf_node(Z_scaled,y,effective_weights,feature_bank,right,W_root,depth+1,rng)
        return node

    def _build_gbdt_node(self,Z_scaled,g,h,subsample_mask,feature_bank,M_node,G_node,H_node,l2_lambda,gamma,depth,rng):
        if self.tree_method != "exact":
            raise NotImplementedError("independent numerical oracle currently covers exact")
        node_id=self.node_counter_; self.node_counter_+=1
        active=(M_node>0) & (subsample_mask[:,None]>0)
        G=np.array([g[active[:,ch],ch].sum() for ch in range(2)])
        H=np.array([h[active[:,ch],ch].sum() for ch in range(2)])
        leaf=NativeOPNsNode(node_id,depth,True,leaf_weights=-G/(H+l2_lambda))
        if (self.max_depth is not None and depth>=self.max_depth) or np.any(H<2*self.min_samples_leaf): return leaf
        best=None
        for cand in self._sample_node_candidates(feature_bank,rng):
            V=values(cand,Z_scaled); chosen=[]
            for ch in range(2):
                channel_best=None
                for threshold in thresholds(V[:,ch],active[:,ch]):
                    self.search_counters_['threshold_evaluations'] += 1
                    left=active[:,ch] & (V[:,ch]<=threshold); right=active[:,ch] & ~left
                    gl=g[left,ch].sum(); gr=g[right,ch].sum(); hl=h[left,ch].sum(); hr=h[right,ch].sum()
                    if min(hl,hr)<self.min_samples_leaf: continue
                    gain=.5*(gl*gl/(hl+l2_lambda)+gr*gr/(hr+l2_lambda)-G[ch]*G[ch]/(H[ch]+l2_lambda))-gamma
                    if channel_best is None or gain>channel_best[0]+1e-12: channel_best=(gain,threshold)
                chosen.append(channel_best)
            if any(x is None for x in chosen): continue
            gain=(chosen[0][0]+chosen[1][0])/2; theta=[chosen[0][1],chosen[1][1]]
            if gain>0 and prefer(gain,cand.candidate_id,theta,best): best=(gain,cand.candidate_id,theta,V)
        if best is None: return leaf
        _,cid,theta,V=best; left=M_node*(V<=theta); right=M_node-left
        node=NativeOPNsNode(node_id,depth,False,cid,*theta,leaf_weights=leaf.leaf_weights)
        node.left_child=self._build_gbdt_node(Z_scaled,g,h,subsample_mask,feature_bank,left,None,None,l2_lambda,gamma,depth+1,rng)
        node.right_child=self._build_gbdt_node(Z_scaled,g,h,subsample_mask,feature_bank,right,None,None,l2_lambda,gamma,depth+1,rng)
        return node

    def _predict(self,Z,bank,rf):
        shape=(len(Z),self.n_classes_,2) if rf else (len(Z),2)
        result=np.empty(shape)
        for row in range(len(Z)):
            for ch in range(2):
                node=self.root
                while not node.is_leaf:
                    v=values(bank.get_candidate(node.candidate_id),Z[row:row+1])[0,ch]
                    t=node.theta_p if ch==0 else node.theta_q
                    node=node.left_child if v<=t else node.right_child
                if rf: result[row,:,ch]=node.leaf_probs[:,ch]
                else: result[row,ch]=node.leaf_weights[ch]
        return result

    def predict_tree_proba(self,Z_scaled,feature_bank):
        return self._predict(Z_scaled,feature_bank,True)

    def predict_tree_weights(self,Z_scaled,feature_bank):
        return self._predict(Z_scaled,feature_bank,False)


class RealEquivalentRF(NativeOPNsRandomForestClassifier):
    tree_type=RealEquivalentTree


class RealEquivalentGBDT(NativeOPNsGBDTClassifier):
    tree_type=RealEquivalentTree

    @staticmethod
    def binary_objective(F,y,w):
        P=expit(F)
        W=np.asarray(w)[:,None]
        return W*np.logaddexp(0.,(1-2*np.asarray(y)[:,None])*F), W*(P-np.asarray(y)[:,None]), W*P*(1-P)

    @staticmethod
    def multiclass_objective(F,y,w,K):
        normalizer=logsumexp(F,axis=1,keepdims=True)
        P=np.exp(F-normalizer)
        Y=np.eye(K)[y][:,:,None]
        W=np.asarray(w)[:,None,None]
        loss=np.asarray(w)[:,None]*(normalizer[:,0,:]-F[np.arange(len(F)),y,:])
        return loss,W*(P-Y),2*W*P*(1-P)


class LiteralLiftTree(NativeOPNsTree):
    """Named shared-route contract: only diagonal axes; identical masks and tie order."""
    def _sample_node_candidates(self, feature_bank, rng):
        selected=super()._sample_node_candidates(feature_bank,rng)
        if any(candidate.kind != "axis" for candidate in selected):
            raise ValueError("literal shared-route model requires rho=0")
        return selected

    def fit_rf(self,*args,**kwargs):
        if self.rho_param != 0 or self.tree_method != "exact":
            raise ValueError("literal shared-route model requires rho=0 and exact")
        super().fit_rf(*args,**kwargs)
        self._verify_shared_route(self.root)
        return self

    def fit_gbdt(self,*args,**kwargs):
        if self.rho_param != 0 or self.tree_method != "exact":
            raise ValueError("literal shared-route model requires rho=0 and exact")
        super().fit_gbdt(*args,**kwargs)
        self._verify_shared_route(self.root)
        return self

    def _verify_shared_route(self,node):
        if node.is_leaf:
            values=node.leaf_probs if node.leaf_probs is not None else node.leaf_weights
            if not np.array_equal(values[...,0],values[...,1]):
                raise AssertionError("literal leaf values must remain diagonal")
        else:
            if node.theta_p != node.theta_q or node.default_p != node.default_q:
                raise AssertionError("literal channels must use the same threshold and missing direction")
            self._verify_shared_route(node.left_child);self._verify_shared_route(node.right_child)


class LiteralLiftRF(NativeOPNsRandomForestClassifier):
    tree_type=LiteralLiftTree
    def __init__(self,*args,**kwargs):
        kwargs['rho_param']=0.
        super().__init__(*args,**kwargs)


class LiteralLiftGBDT(NativeOPNsGBDTClassifier):
    tree_type=LiteralLiftTree
    def __init__(self,*args,**kwargs):
        kwargs['rho_param']=0.
        super().__init__(*args,**kwargs)
