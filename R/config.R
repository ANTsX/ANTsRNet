
# Python packages required by ANTsRNet in addition to the legacy Keras stack
# declared by `keras::py_require_legacy_keras()` (tf-keras, tensorflow,
# numpy < 2), plus the TensorFlow cap that numpy < 2 requires.
antsxnetPythonPackages <- function()
{
  # TensorFlow stopped publishing macOS x86_64 wheels after 2.16, while
  # tensorflow-probability >= 0.25 requires TensorFlow >= 2.18 (checked at
  # import time, not in its package metadata), so cap it on that platform.
  tfp <- "tensorflow-probability[tf]"
  if( Sys.info()[["sysname"]] == "Darwin" && Sys.info()[["machine"]] == "x86_64" )
    {
    tfp <- "tensorflow-probability[tf]<0.25"
    }
  # TensorFlow >= 2.20 wheels declare numpy >= 1.26 but are built against the
  # NumPy 2 C-API, so with the numpy < 2 that legacy Keras needs they fail at
  # import ("compiled against NumPy C-API version 0x12") and segfault when
  # converting arrays.  2.19 is the last release that works with numpy 1.x.
  c( "tensorflow<2.20", "h5py", "scipy", tfp )
}

# Set default options when package is loaded
.onLoad <- function( libname, pkgname )
{
  # ANTsRNet is written against the Keras 2 API (R6 custom layers, legacy
  # HDF5 pretrained weights), so with TensorFlow >= 2.16 the legacy
  # 'tf-keras' implementation must be used rather than Keras 3.  Declare the
  # Python requirements with reticulate's `py_require()` so that, by default,
  # reticulate provisions a matching ephemeral environment.  Users managing
  # their own Python environment (e.g. via RETICULATE_PYTHON) can opt out with
  # `Sys.setenv(ANTSXNET_PY_REQUIRE = "false")` before loading the package.
  pyRequire <- tolower( Sys.getenv( "ANTSXNET_PY_REQUIRE", "true" ) )
  if( ! pyRequire %in% c( "0", "false", "no" ) )
    {
    try( {
      keras::py_require_legacy_keras( extra_packages = FALSE )
      # Legacy Keras needs numpy < 2, and no TensorFlow release has wheels
      # for both numpy < 2 and Python >= 3.13, so cap the Python version
      # (reticulate's default may otherwise be 3.13+, which cannot resolve).
      reticulate::py_require( antsxnetPythonPackages(),
                              python_version = ">=3.10,<3.13" )
      }, silent = TRUE )
    } else if( Sys.getenv( "TF_USE_LEGACY_KERAS" ) == "" ) {
    Sys.setenv( TF_USE_LEGACY_KERAS = "1" )
    }

  # TensorFlow's autograph writes __autograph_generated_file*.py (and a
  # __pycache__) into Python's temp dir and removes them only from a Python
  # atexit hook, which never runs because R exits without finalizing Python.
  # Under R CMD check that leaves "detritus in the temp directory", so point
  # Python at R's per-session tempdir() (deleted when R exits). Only done
  # during R CMD check, and only before Python is initialized (Python reads
  # TMPDIR once).
  if( nzchar( Sys.getenv( "_R_CHECK_PACKAGE_NAME_" ) ) &&
      !reticulate::py_available( initialize = FALSE ) )
    {
    Sys.setenv( TMPDIR = tempdir() )
    }

  op <- options()
  op.antsxnet <- list(
    antsxnet.deterministic = FALSE,
    antsxnet.randomSeed = NULL
  )
  toSet <- !( names( op.antsxnet ) %in% names( op ) )
  if( any( toSet ) ) {
    options( op.antsxnet[toSet] )
  } 
  invisible()
}

#' Set ANTXNet deterministic behavior
#'
#' @param on Set deterministic behavior.
#' @param seedValue Assign random seed value.
#'
#' @export setANTsXNetDeterministic
setANTsXNetDeterministic <- function( on = TRUE, seedValue = 123 ) 
{
  options( antsxnet.deterministic = on )
  if( on ) {
    try({
      ANTsR::setANTsDeterministic( on, seedValue = seedValue )
    }, silent = TRUE )
    if( !is.null( seedValue ) ) {
      set.seed( seedValue )
      options( antsxnet.randomSeed = seedValue )
    }
  }
}
