# Download a test fixture with base R; skip the test (rather than passing an
# empty/HTML file to antsImageRead(), which can crash ANTsRCore) when the
# download is unavailable.
download_test_file <- function(url, destfile = tempfile(fileext = ".nii.gz")) {
  status <- tryCatch(
    utils::download.file(url, destfile, mode = "wb", quiet = TRUE),
    error = function(e) 1L, warning = function(w) 1L)
  if (status != 0 || !file.exists(destfile) || file.size(destfile) == 0) {
    testthat::skip(paste("Could not download test data from", url))
  }
  destfile
}
