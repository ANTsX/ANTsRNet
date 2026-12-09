# applyDBPN4x.R helpers on real ANTs images, using a small untrained network
# so no pretrained weights need to be downloaded.

test_that( "linMatchIntensity returns an image with the source header", {
  skip_if_not_installed( "ANTsR" )
  sourceImage <- ANTsR::antsImageRead( ANTsR::getANTsRData( "r16" ) )
  referenceImage <- ANTsR::antsImageRead( ANTsR::getANTsRData( "r64" ) )
  matched <- linMatchIntensity( sourceImage, referenceImage )
  expect_s4_class( matched, "antsImage" )
  expect_equal( dim( matched ), dim( sourceImage ) )
  expect_equal( ANTsR::antsGetSpacing( matched ), ANTsR::antsGetSpacing( sourceImage ) )
} )

test_that( "applySuperResolutionModel / applySuperResolutionModelPatch upsample", {
  skip_if_no_keras()
  skip_if_not_installed( "ANTsR" )

  image <- ANTsR::antsImageRead( ANTsR::getANTsRData( "r16" ) )
  image <- ANTsR::resampleImage( image, c( 24, 24 ), useVoxels = TRUE, interpType = 0 )

  model <- createDeepBackProjectionNetworkModel2D( list( NULL, NULL, 1L ),
    numberOfBaseFilters = 8, numberOfFeatureFilters = 16, numberOfBackProjectionStages = 2,
    convolutionKernelSize = c( 6, 6 ), strides = c( 2, 2 ) )

  superResolved <- suppressWarnings( applySuperResolutionModel( image, model = model ) )
  expect_s4_class( superResolved, "antsImage" )
  expect_equal( dim( superResolved ), 2 * dim( image ) )
  expect_equal( ANTsR::antsGetSpacing( superResolved ), ANTsR::antsGetSpacing( image ) / 2 )

  patchResolved <- suppressWarnings( applySuperResolutionModelPatch( image, model = model,
    lowResolutionPatchSize = 8, strideLength = 4 ) )
  expect_equal( dim( patchResolved ), 2 * dim( image ) )

  maskedResolved <- suppressWarnings( applySuperResolutionModelPatch( image, model = model,
    mask = ANTsR::getMask( image ), targetRange = c( -1, 1 ),
    lowResolutionPatchSize = 8, strideLength = 4 ) )
  expect_equal( dim( maskedResolved ), 2 * dim( image ) )
} )
