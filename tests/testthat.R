library(testthat)

# TensorFlow's autograph writes __autograph_generated_file*.py into Python's
# temp dir and never removes them, which R CMD check reports as detritus.
# Point Python at R's per-session tempdir() (deleted when R exits) before
# Python is initialised.
Sys.setenv(TMPDIR = tempdir())

library(ANTsRNet)

have_keras = keras::is_keras_available()
test_check("ANTsRNet")
