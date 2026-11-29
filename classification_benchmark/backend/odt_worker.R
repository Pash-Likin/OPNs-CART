args <- commandArgs(trailingOnly=TRUE)
folder <- normalizePath(args[[1]], winslash="/")
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
library(ODRF)
library(jsonlite)
p <- fromJSON(file.path(folder, "r_parameters.json"))
X <- as.matrix(read.csv(file.path(folder, "train_X.csv"), header=FALSE))
Q <- as.matrix(read.csv(file.path(folder, "test_X.csv"), header=FALSE))
encoded_y <- scan(file.path(folder, "train_y.csv"), quiet=TRUE)
class_width <- nchar(as.character(p$n_classes - 1L))
class_labels <- sprintf(paste0("%0", class_width, "d"), seq.int(0L, p$n_classes - 1L))
y <- factor(class_labels[encoded_y + 1L], levels=class_labels)
set.seed(p$seed)
fit_start <- proc.time()
tree <- ODT(X=X, y=y, split="gini", lambda=p$lambda, NodeRotateFun="RotMatPPO",
            paramList=list(model=p$projection_model, numProj=p$numProj),
            MaxDepth=p$max_depth + 1L, MinLeaf=p$odrf_min_leaf,
            Xscale="No", TreeRandRotate=FALSE, Xcat=0)
fit_elapsed <- proc.time() - fit_start
prediction_rng <- .Random.seed
saveRDS(prediction_rng, file.path(folder, "prediction_rng.rds"))
predict_start <- proc.time()
prediction <- match(as.character(predict(tree, Q, type="pred")), class_labels) - 1L
probability <- predict(tree, Q, type="prob")
predict_elapsed <- proc.time() - predict_start
if (is.null(dim(probability))) stop("Probability matrix unexpectedly collapsed")
probability <- as.matrix(probability)
if (!is.null(colnames(probability))) {
    probability <- probability[, class_labels, drop=FALSE]
}
write.table(prediction, file.path(folder, "r_prediction.csv"), row.names=FALSE, col.names=FALSE, sep=",")
write.table(probability, file.path(folder, "r_probability.csv"), row.names=FALSE, col.names=FALSE, sep=",")
saveRDS(tree, file.path(folder, "model.rds"))
restored <- readRDS(file.path(folder, "model.rds"))
.Random.seed <- prediction_rng
restored_prediction <- match(as.character(predict(restored, Q, type="pred")), class_labels) - 1L
if (!identical(prediction, restored_prediction)) stop("Saved ODT predictions differ after reload")
meta <- list(native_class_label_encoding="fixed_width_decimal", native_class_labels=class_labels,
             package=as.character(packageVersion("ODRF")), R=R.version.string,
             projection_model=p$projection_model, odrf_min_leaf=tree$tree$MinLeaf,
             minimum_child_support=tree$tree$MinLeaf + 1L,
             nodes=length(tree$structure$nodeDepth),
             leaves=sum(tree$structure$childNode == 0),
             depth=max(tree$structure$nodeDepth) - 1L,
             fit_seconds=unname(fit_elapsed[["elapsed"]]),
             fit_cpu_seconds=unname(fit_elapsed[["user.self"]] + fit_elapsed[["sys.self"]]),
             predict_seconds=unname(predict_elapsed[["elapsed"]]), native_predict_proba=TRUE,
             native_model_reload_verified=TRUE, native_prediction_rng_saved=TRUE,
             reload_rng_policy="restore the RNG state captured before the first native class prediction")
write_json(meta, file.path(folder, "native_metadata.json"), auto_unbox=TRUE, pretty=TRUE, digits=17)
