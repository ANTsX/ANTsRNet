skip_if_no_keras_ssd <- function() {
  skip_if_not_installed("keras")
  if (!keras::is_keras_available()) skip("Keras is not available")
}

# The class, location and anchor-box heads must predict the same number of
# boxes per layer, otherwise the final concatenation fails.  With the default
# aspect ratios, SSD300 has 38^2*4 + 19^2*6 + 10^2*6 + 5^2*6 + 3^2*4 + 1*4
# = 8732 boxes.
test_that("createSsdModel2D builds with consistent box counts", {
  skip_if_no_keras_ssd()
  numberOfOutputs <- 2
  model <- createSsdModel2D(c(300, 300, 3), numberOfOutputs = numberOfOutputs)
  expect_equal(unlist(model$ssdModel$output_shape),
               c(8732, numberOfOutputs + 4 + 8))
})

test_that("createSsdModel3D builds with consistent box counts", {
  skip_if_no_keras_ssd()
  skip_on_cran()
  numberOfOutputs <- 2
  model <- createSsdModel3D(c(300, 300, 300, 1), numberOfOutputs = numberOfOutputs)
  # 38^3*5 + 19^3*8 + 10^3*8 + 5^3*8 + 3^3*5 + 1*5
  expect_equal(unlist(model$ssdModel$output_shape),
               c(338372, numberOfOutputs + 6 + 12))
})
