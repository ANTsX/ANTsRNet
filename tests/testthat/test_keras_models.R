# Every exported model builder should construct under the current Keras, and
# (where cheap) run a forward pass.  Sizes and filter counts are reduced from
# the defaults to keep memory and run time small; the code paths are the same.

s2 <- c( 64L, 64L, 1L )
s3 <- c( 32L, 32L, 32L, 1L )

modelCases <- list(
  list( "createAlexNetModel2D", list( s2, numberOfOutputs = 2, numberOfDenseUnits = 32 ) ),
  list( "createAlexNetModel3D", list( s3, numberOfOutputs = 2, numberOfDenseUnits = 32 ) ),
  list( "createAutoencoderModel", list( numberOfUnitsPerLayer = c( 64, 32, 16 ) ) ),
  list( "createConvolutionalAutoencoderModel2D", list( s2 ) ),
  list( "createConvolutionalAutoencoderModel3D", list( s3 ) ),
  list( "createDeepBackProjectionNetworkModel2D", list( c( 16L, 16L, 1L ), numberOfBaseFilters = 8,
    numberOfFeatureFilters = 16, numberOfBackProjectionStages = 2 ) ),
  list( "createDeepBackProjectionNetworkModel3D", list( c( 8L, 8L, 8L, 1L ), numberOfBaseFilters = 4,
    numberOfFeatureFilters = 8, numberOfBackProjectionStages = 2 ) ),
  list( "createDenoisingAutoEncoderSuperResolutionModel2D", list( s2 ) ),
  list( "createDenoisingAutoEncoderSuperResolutionModel3D", list( s3 ) ),
  list( "createDenseModel", list( inputVectorSize = 20 ) ),
  list( "createDenseNetModel2D", list( s2, numberOfOutputs = 2 ) ),
  list( "createDenseNetModel3D", list( s3, numberOfOutputs = 2 ) ),
  list( "createDenseUnetModel2D", list( s2, numberOfLayersPerDenseBlock = c( 1, 1, 1, 1 ),
    growthRate = 4, initialNumberOfFilters = 8 ) ),
  list( "createDenseUnetModel3D", list( s3, numberOfLayersPerDenseBlock = c( 1, 1, 1, 1 ),
    growthRate = 4, initialNumberOfFilters = 8 ) ),
  list( "createEnhancedDeepSuperResolutionModel2D", list( s2, numberOfFilters = 16,
    numberOfResidualBlocks = 2 ) ),
  list( "createExpandedSuperResolutionModel2D", list( s2 ) ),
  list( "createExpandedSuperResolutionModel3D", list( s3 ) ),
  list( "createFullyConvolutionalVggModel2D", list( s2, lowestResolution = 8 ) ),
  list( "createFullyConvolutionalVggModel3D", list( s3, lowestResolution = 4 ) ),
  list( "createGoogLeNetModel2D", list( c( 224L, 224L, 3L ), numberOfOutputs = 2 ), predict = FALSE ),
  list( "createHippMapp3rUnetModel3D", list( c( 32L, 32L, 32L, 1L ) ) ),
  list( "createHyperMapp3rUnetModel3D", list( s3 ) ),
  list( "createHypothalamusUnetModel3D", list( c( 32L, 32L, 32L ) ) ),
  list( "createImageSuperResolutionModel2D", list( s2 ) ),
  list( "createImageSuperResolutionModel3D", list( s3 ) ),
  list( "createNoBrainerUnetModel3D", list( s3 ) ),
  list( "createPartialConvolutionUnetModel2D", list( c( 64L, 64L, 1L ),
    numberOfFilters = c( 4, 8, 8, 8, 8, 8 ), kernelSize = c( 7, 5, 5, 3, 3, 3 ) ), predict = FALSE ),
  list( "createPartialConvolutionUnetModel3D", list( c( 32L, 32L, 32L, 1L ),
    numberOfFilters = c( 4, 8, 8, 8, 8 ), kernelSize = c( 7, 5, 5, 3, 3 ) ), predict = FALSE ),
  list( "createResNetModel2D", list( s2, numberOfOutputs = 2, lowestResolution = 8,
    residualBlockSchedule = c( 1, 1, 1, 1 ) ) ),
  list( "createResNetModel3D", list( s3, numberOfOutputs = 2, lowestResolution = 4,
    residualBlockSchedule = c( 1, 1, 1, 1 ) ) ),
  list( "createResNetSuperResolutionModel2D", list( s2 ) ),
  list( "createResNetSuperResolutionModel3D", list( s3 ) ),
  list( "createResNetWithSpatialTransformerNetworkModel2D", list( s2, numberOfOutputs = 2,
    lowestResolution = 8, residualBlockSchedule = c( 1, 1, 1, 1 ), resampledSize = c( 32, 32 ) ) ),
  list( "createResNetWithSpatialTransformerNetworkModel3D", list( s3, numberOfOutputs = 2,
    lowestResolution = 4, residualBlockSchedule = c( 1, 1, 1, 1 ), resampledSize = c( 16, 16, 16 ) ) ),
  list( "createResUnetModel2D", list( s2 ) ),
  list( "createResUnetModel3D", list( s3 ) ),
  list( "createRmnetGenerator", list(), predict = FALSE ),
  list( "createShivaUnetModel3D", list(), predict = FALSE ),
  list( "createSimpleClassificationWithSpatialTransformerNetworkModel2D", list( s2 ) ),
  list( "createSimpleClassificationWithSpatialTransformerNetworkModel3D", list( s3 ) ),
  list( "createSimpleFullyConvolutionalNeuralNetworkModel3D", list( list( NULL, NULL, NULL, 1L ) ), predict = FALSE ),
  list( "createSsd7Model2D", list( c( 256L, 256L, 1L ), numberOfOutputs = 2 ), predict = FALSE ),
  list( "createSysuMediaUnetModel2D", list( c( 200L, 200L, 2L ) ), predict = FALSE ),
  list( "createSysuMediaUnetModel3D", list( c( 64L, 64L, 64L, 1L ) ), predict = FALSE ),
  list( "createUnetModel2D", list( s2 ) ),
  list( "createUnetModel3D", list( s3 ) ),
  list( "createVggModel2D", list( s2, numberOfOutputs = 2, lowestResolution = 8, numberOfDenseUnits = 32 ) ),
  list( "createVggModel3D", list( s3, numberOfOutputs = 2, lowestResolution = 4, numberOfDenseUnits = 32 ) ),
  list( "createWideResNetModel2D", list( s2, numberOfOutputs = 2 ) ),
  list( "createWideResNetModel3D", list( s3, numberOfOutputs = 2 ) )
)

for( modelCase in modelCases )
  {
  local( {
    fn <- modelCase[[1]]
    args <- modelCase[[2]]
    doPredict <- if( is.null( modelCase$predict ) ) TRUE else modelCase$predict

    test_that( paste( fn, "builds", if( doPredict ) "and predicts" else "" ), {
      skip_if_no_keras()

      model <- suppressWarnings( do.call( getExportedValue( "ANTsRNet", fn ), args ) )
      if( ! inherits( model, "keras.engine.training.Model" ) &&
          ! inherits( model, "tf_keras.src.engine.training.Model" ) && is.list( model ) )
        {
        model <- model[[1]]   # e.g. SSD returns list( model, anchorBoxes )
        }
      expect_gt( model$count_params(), 0 )

      if( doPredict )
        {
        inputs <- lapply( model$inputs, function( input ) {
          shape <- unlist( lapply( input$shape$as_list()[-1], function( d ) if( is.null( d ) ) 16L else d ) )
          randomArray( 1L, shape )
          } )
        prediction <- model$predict( if( length( inputs ) == 1 ) inputs[[1]] else inputs, verbose = 0L )
        predictions <- if( is.list( prediction ) ) prediction else list( prediction )
        for( p in predictions )
          {
          expect_true( all( is.finite( p ) ) )
          }
        }
    } )
  } )
  }

test_that( "createSysuMediaUnetModel2D works with its default anatomy", {
  skip_if_no_keras()
  model <- createSysuMediaUnetModel2D( c( 200L, 200L, 1L ) )
  expect_gt( model$count_params(), 0 )
} )
