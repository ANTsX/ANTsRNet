test_that("SYSU Media WMH segmentation runs", {
  skip_if_not_installed("ANTsRNet")
  skip_if_not_installed("ANTsR")
  skip_if_no_keras()
  library(ANTsR); library(ANTsRNet)

  t1_file <- tempfile(fileext = ".nii.gz")
  flair_file <- tempfile(fileext = ".nii.gz")
  download_test_file("https://ndownloader.figshare.com/files/40251796", t1_file)
  download_test_file("https://ndownloader.figshare.com/files/40251793", flair_file)

  t1 <- antsImageRead(t1_file)
  flair <- antsImageRead(flair_file)

  wmh <- sysuMediaWmhSegmentation(flair, t1)
  expect_s4_class(wmh, "antsImage")
})

test_that("Hypermapp3r WMH segmentation runs", {
  skip_if_not_installed("ANTsRNet")
  skip_if_not_installed("ANTsR")
  skip_if_no_keras()
  library(ANTsR); library(ANTsRNet)

  t1_file <- tempfile(fileext = ".nii.gz")
  flair_file <- tempfile(fileext = ".nii.gz")
  download_test_file("https://ndownloader.figshare.com/files/40251796", t1_file)
  download_test_file("https://ndownloader.figshare.com/files/40251793", flair_file)

  t1 <- antsImageRead(t1_file)
  flair <- antsImageRead(flair_file)

  wmh <- hyperMapp3rSegmentation(t1, flair)
  expect_s4_class(wmh, "antsImage")
})

test_that("SHIVA WMH segmentation runs with all models", {
  skip_if_not_installed("ANTsRNet")
  skip_if_not_installed("ANTsR")
  skip_if_no_keras()
  library(ANTsR); library(ANTsRNet)

  t1_file <- tempfile(fileext = ".nii.gz")
  flair_file <- tempfile(fileext = ".nii.gz")
  download_test_file("https://ndownloader.figshare.com/files/40251796", t1_file)
  download_test_file("https://ndownloader.figshare.com/files/40251793", flair_file)

  t1 <- antsImageRead(t1_file)
  flair <- antsImageRead(flair_file)

  wmh <- shivaWmhSegmentation(flair, t1, whichModel = "all")
  expect_s4_class(wmh, "antsImage")
})

test_that("SHIVA PVS segmentation runs with all models", {
  skip_if_not_installed("ANTsRNet")
  skip_if_not_installed("ANTsR")
  skip_if_no_keras()
  library(ANTsR); library(ANTsRNet)

  t1_file <- tempfile(fileext = ".nii.gz")
  flair_file <- tempfile(fileext = ".nii.gz")
  download_test_file("https://ndownloader.figshare.com/files/48675367", t1_file)
  download_test_file("https://ndownloader.figshare.com/files/48675352", flair_file)

  t1 <- antsImageRead(t1_file)
  flair <- antsImageRead(flair_file)

  pvs <- shivaPvsSegmentation(t1, flair, whichModel = "all")
  expect_s4_class(pvs, "antsImage")
})
