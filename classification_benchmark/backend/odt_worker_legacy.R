args <- commandArgs(trailingOnly=TRUE)
folder <- normalizePath(args[[1]],winslash="/")
.libPaths(c(Sys.getenv("R_LIBS_USER"),.libPaths()))
library(ODRF)
library(jsonlite)
p <- fromJSON(file.path(folder,"r_parameters.json"))
X <- as.matrix(read.csv(file.path(folder,"train_X.csv"),header=FALSE))
Q <- as.matrix(read.csv(file.path(folder,"test_X.csv"),header=FALSE))
y <- factor(scan(file.path(folder,"train_y.csv"),quiet=TRUE),levels=0:(p$n_classes-1))
set.seed(p$seed)
tree <- ODT(X=X,y=y,split="gini",lambda=p$lambda,NodeRotateFun="RotMatPPO",
            paramList=list(model=p$projection_model,numProj=p$numProj),
            MaxDepth=p$max_depth,MinLeaf=p$min_samples_leaf,Xscale="No",TreeRandRotate=FALSE,Xcat=0)
pred <- as.integer(as.character(predict(tree,Q,type="pred")))
prob <- predict(tree,Q,type="prob")
if(is.null(dim(prob))) stop("Probability matrix unexpectedly collapsed")
prob <- as.matrix(prob)
if(!is.null(colnames(prob))) prob <- prob[,as.character(0:(p$n_classes-1)),drop=FALSE]
write.table(pred,file.path(folder,"r_prediction.csv"),row.names=FALSE,col.names=FALSE,sep=",")
write.table(prob,file.path(folder,"r_probability.csv"),row.names=FALSE,col.names=FALSE,sep=",")
saveRDS(tree,file.path(folder,"model.rds"))
meta <- list(package=as.character(packageVersion("ODRF")),R=R.version.string,projection_model=p$projection_model,
             nodes=length(tree$structure$nodeDepth),depth=max(tree$structure$nodeDepth),native_predict_proba=TRUE)
write_json(meta,file.path(folder,"r_metadata.json"),auto_unbox=TRUE,pretty=TRUE)

