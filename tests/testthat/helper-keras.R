# Helpers for the Keras compatibility tests (test_keras_*.R).
#
# These tests exercise model construction, custom layers and training loops
# against whatever TensorFlow / Keras 2 (tf-keras) the session provides, so
# that API changes in newer Keras releases surface as test failures rather
# than silently (e.g. `optimizer_adam( lr = )` being ignored).

kerasIsUsable <- local( {
  usable <- NULL
  function()
    {
    if( is.null( usable ) )
      {
      usable <<- tryCatch( {
        tensorflow::tf$constant( 1 )
        keras::optimizer_adam( learning_rate = 0.001 )
        # pretrained networks are stored as HDF5
        reticulate::py_module_available( "h5py" )
        }, error = function( e ) FALSE )
      }
    usable
    }
} )

# Skip unless Keras is usable, then start from a fresh Keras session so layer
# names and graph state do not leak between tests.
skip_if_no_keras <- function()
{
  testthat::skip_on_cran()
  if( ! kerasIsUsable() )
    {
    testthat::skip( "TensorFlow / Keras is not available" )
    }
  keras::k_clear_session()
  invisible( TRUE )
}

randomArray <- function( ... )
{
  dims <- c( ... )
  array( stats::runif( prod( dims ) ), dim = dims )
}
