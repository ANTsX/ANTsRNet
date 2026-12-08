# Short training runs of the GAN / clustering classes.  These compile several
# models per class (one optimizer each, see makeOptimizer()) and, for WGAN-GP,
# use a tf$GradientTape critic step, so they cover the training-time APIs.

trainQuietly <- function( expr )
{
  utils::capture.output( result <- suppressWarnings( expr ) )
  invisible( result )
}

X2 <- randomArray( 8L, 28L, 28L, 1L )

test_that( "VanillaGanModel trains", {
  skip_if_no_keras()
  gan <- VanillaGanModel$new( inputImageSize = c( 28L, 28L, 1L ), latentDimension = 16L )
  expect_no_error( trainQuietly( gan$train( X2, numberOfEpochs = 2, batchSize = 4 ) ) )
} )

test_that( "DeepConvolutionalGanModel trains", {
  skip_if_no_keras()
  gan <- DeepConvolutionalGanModel$new( inputImageSize = c( 28L, 28L, 1L ), latentDimension = 16L )
  expect_no_error( trainQuietly( gan$train( X2, numberOfEpochs = 2, batchSize = 4 ) ) )
} )

test_that( "WassersteinGanModel trains", {
  skip_if_no_keras()
  gan <- WassersteinGanModel$new( inputImageSize = c( 28L, 28L, 1L ), latentDimension = 16L )
  expect_no_error( trainQuietly( gan$train( X2, numberOfEpochs = 2, batchSize = 4 ) ) )
} )

test_that( "ImprovedWassersteinGanModel trains without disabling eager execution", {
  skip_if_no_keras()
  gan <- ImprovedWassersteinGanModel$new( inputImageSize = c( 28L, 28L, 1L ), latentDimension = 16L )

  noise <- matrix( stats::rnorm( 4 * 16 ), nrow = 4 )
  criticLoss <- gan$trainCriticOnBatch( X2[1:4,,,, drop = FALSE], noise )
  expect_named( criticLoss, c( "loss", "wasserstein", "gradientPenalty" ) )
  expect_true( all( is.finite( criticLoss ) ) )
  expect_gte( criticLoss[["gradientPenalty"]], 0 )

  expect_no_error( trainQuietly( gan$train( X2, numberOfEpochs = 2, batchSize = 4 ) ) )
  expect_true( tensorflow::tf$executing_eagerly() )
} )

test_that( "CycleGanModel trains", {
  skip_if_no_keras()
  XA <- randomArray( 4L, 32L, 32L, 1L )
  XB <- randomArray( 4L, 32L, 32L, 1L )
  gan <- CycleGanModel$new( inputImageSize = c( 32L, 32L, 1L ) )
  expect_no_error( trainQuietly( gan$train( XA, XB, numberOfEpochs = 2, batchSize = 2 ) ) )
} )

test_that( "SuperResolutionGanModel trains at a non-256 size", {
  skip_if_no_keras()
  XL <- randomArray( 4L, 16L, 16L, 3L )
  XH <- randomArray( 4L, 32L, 32L, 3L )
  gan <- SuperResolutionGanModel$new( lowResolutionImageSize = c( 16L, 16L, 3L ),
    scaleFactor = 2, useImageNetWeights = FALSE, numberOfResidualBlocks = 2 )
  expect_equal( gan$discriminatorPatchSize, c( 2L, 2L, 1L ) )
  expect_no_error( trainQuietly( gan$train( XL, XH, numberOfEpochs = 2, batchSize = 2 ) ) )
} )

test_that( "DeepEmbeddedClusteringModel pretrains and fits", {
  skip_if_no_keras()
  X <- matrix( stats::runif( 64 * 10 ), 64, 10 )
  dec <- DeepEmbeddedClusteringModel$new( numberOfUnitsPerLayer = c( 10, 8, 4 ), numberOfClusters = 3 )
  trainQuietly( dec$pretrain( X, epochs = 2L, batchSize = 16L ) )
  dec$compile( optimizer = keras::optimizer_sgd( learning_rate = 0.01, momentum = 0.9 ), loss = "kld" )
  labels <- trainQuietly( dec$fit( X, maxNumberOfIterations = 20, batchSize = 16, updateInterval = 5 ) )
  expect_length( labels, 64 )
} )
