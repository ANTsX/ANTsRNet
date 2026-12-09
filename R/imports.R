# Package-level imports (kept in one place so the NAMESPACE stays consistent).
#' @rawNamespace import(ANTsRCore, except = c(fastMarchingExtension, robustMatrixTransform, antsImageMutualInformation))
#' @rawNamespace import(ANTsR, except = c(sd, var))
#' @importFrom stats median predict quantile
#' @importFrom utils setTxtProgressBar txtProgressBar
NULL

# `tape` is bound by tensorflow's `with( tf$GradientTape() %as% tape, ...)`.
utils::globalVariables( c( "tape" ) )
