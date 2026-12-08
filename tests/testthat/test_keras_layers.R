# Forward passes through the custom (R6 / KerasLayer) layers.  These call the
# Keras backend directly, so they are where stricter argument checking in
# newer TF-Keras (integer shapes/axes, no TensorShape arithmetic, unique layer
# names) shows up.

expectLayerOutput <- function( shape, build, numberOfInputs = 1L, expectedShape = NULL )
{
  inputs <- lapply( seq_len( numberOfInputs ), function( i ) keras::layer_input( shape = shape ) )
  output <- suppressWarnings( build( if( numberOfInputs == 1L ) inputs[[1]] else inputs ) )
  model <- keras::keras_model( inputs, output )

  x <- lapply( seq_len( numberOfInputs ), function( i ) randomArray( 2L, shape ) )
  prediction <- model$predict( if( numberOfInputs == 1L ) x[[1]] else x, verbose = 0L )
  if( is.list( prediction ) )
    {
    # e.g. partial convolutions return list( output, updatedMask )
    for( p in prediction )
      {
      expect_true( all( is.finite( p ) ) )
      }
    prediction <- prediction[[1]]
    }

  expect_true( all( is.finite( prediction ) ) )
  if( ! is.null( expectedShape ) )
    {
    expect_equal( dim( prediction ), c( 2L, expectedShape ) )
    }
  invisible( prediction )
}

s2 <- c( 16L, 16L, 8L )
s3 <- c( 8L, 8L, 8L, 8L )

test_that( "layer_activation_log_softmax", {
  skip_if_no_keras()
  expectLayerOutput( s2, function( x ) layer_activation_log_softmax( x ), expectedShape = s2 )
} )

test_that( "layer_attention_2d / 3d", {
  skip_if_no_keras()
  expectLayerOutput( s2, function( x ) layer_attention_2d( x, numberOfChannels = 8L ), expectedShape = s2 )
  keras::k_clear_session()
  expectLayerOutput( s3, function( x ) layer_attention_3d( x, numberOfChannels = 8L ), expectedShape = s3 )
} )

test_that( "AttentionAugmentationLayer2D constructs and accepts isRelative", {
  skip_if_no_keras()
  layer <- AttentionAugmentationLayer2D$new( depthOfQueries = 8L, depthOfValues = 8L,
    numberOfHeads = 2L, isRelative = FALSE )
  expect_false( layer$isRelative )
  expect_identical( layer$channelAxis, -1L )
} )

test_that( "layer_attention_augmentation_2d forward pass", {
  # build()/call() are an unfinished port (they reference undefined `q`, `k`,
  # `v` and `self$axis`); its only consumer,
  # layer_attention_augmented_convolution_block_2d(), stops with
  # "Not finished yet".  Remove this skip once the layer is completed.
  skip( "AttentionAugmentationLayer2D call() is not implemented yet" )
} )

test_that( "layer_efficient_attention_2d / 3d (all variants)", {
  skip_if_no_keras()
  expectLayerOutput( s2, function( x ) layer_efficient_attention_2d( x ), expectedShape = s2 )
  expectLayerOutput( s2, function( x ) layer_efficient_attention_2d( x, numberOfFiltersH = NA ),
    expectedShape = s2 )
  expectLayerOutput( s2, function( x ) layer_efficient_attention_2d( x, doConcatenateFinalLayers = TRUE ),
    expectedShape = c( 16L, 16L, 16L ) )
  keras::k_clear_session()
  expectLayerOutput( s3, function( x ) layer_efficient_attention_3d( x ), expectedShape = s3 )
  expectLayerOutput( s3, function( x ) layer_efficient_attention_3d( x, numberOfFiltersH = NA ),
    expectedShape = s3 )
} )

test_that( "layer_instance_normalization", {
  skip_if_no_keras()
  expectLayerOutput( s2, function( x ) layer_instance_normalization( x ), expectedShape = s2 )
} )

test_that( "layer_l2_normalization_2d / 3d", {
  skip_if_no_keras()
  expectLayerOutput( s2, function( x ) layer_l2_normalization_2d( x ), expectedShape = s2 )
  expectLayerOutput( s3, function( x ) layer_l2_normalization_3d( x ), expectedShape = s3 )
} )

test_that( "layer_mixture_density", {
  skip_if_no_keras()
  expectLayerOutput( 10L, function( x ) layer_mixture_density( x, outputDimension = 2L,
    numberOfMixtures = 3L ), expectedShape = 15L )
} )

test_that( "layer_partial_conv_2d / 3d", {
  skip_if_no_keras()
  expectLayerOutput( s2, function( x ) layer_partial_conv_2d( x, filters = 4L, kernelSize = 3L,
    padding = "same" ), numberOfInputs = 2L )
  expectLayerOutput( s3, function( x ) layer_partial_conv_3d( x, filters = 4L, kernelSize = 3L,
    padding = "same" ), numberOfInputs = 2L )
} )

test_that( "layer_resample_tensor_* and layer_resample_tensor_to_target_tensor_*", {
  skip_if_no_keras()
  expectLayerOutput( s2, function( x ) layer_resample_tensor_2d( x, shape = c( 32L, 32L ),
    interpolationType = "linear" ), expectedShape = c( 32L, 32L, 8L ) )
  expectLayerOutput( s3, function( x ) layer_resample_tensor_3d( x, shape = c( 12L, 12L, 12L ),
    interpolationType = "linear" ), expectedShape = c( 12L, 12L, 12L, 8L ) )
  expectLayerOutput( s2, function( x ) layer_resample_tensor_to_target_tensor_2d( x,
    interpolationType = "linear" ), numberOfInputs = 2L, expectedShape = s2 )
  expectLayerOutput( s3, function( x ) layer_resample_tensor_to_target_tensor_3d( x,
    interpolationType = "linear" ), numberOfInputs = 2L, expectedShape = s3 )
} )

test_that( "layer_spatial_transformer_2d / 3d with an identity transform", {
  skip_if_no_keras()
  expectLayerOutput( s2, function( x ) {
    localization <- x %>% keras::layer_flatten() %>%
      keras::layer_dense( 6L, weights = list( matrix( 0, prod( s2 ), 6 ), array( c( 1, 0, 0, 0, 1, 0 ) ) ) )
    layer_spatial_transformer_2d( list( x, localization ), resampledSize = c( 16L, 16L ) )
    }, expectedShape = s2 )
  expectLayerOutput( s3, function( x ) {
    localization <- x %>% keras::layer_flatten() %>%
      keras::layer_dense( 12L, weights = list( matrix( 0, prod( s3 ), 12 ),
        array( c( 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 ) ) ) )
    layer_spatial_transformer_3d( list( x, localization ), resampledSize = c( 8L, 8L, 8L ) )
    }, expectedShape = s3 )
} )

test_that( "ClusteringLayer and ScaleLayer", {
  skip_if_no_keras()
  expectLayerOutput( 10L, function( x ) keras::create_layer( ClusteringLayer, x,
    list( numberOfClusters = 3L ) ), expectedShape = 3L )
  expectLayerOutput( s2, function( x ) keras::create_layer( ScaleLayer, x, list() ), expectedShape = s2 )
} )
