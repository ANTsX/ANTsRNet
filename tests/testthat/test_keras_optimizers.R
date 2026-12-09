test_that( "optimizers honour learning_rate (TF-Keras >= 2.11 silently drops `lr`)", {
  skip_if_no_keras()

  optimizer <- keras::optimizer_adam( learning_rate = 0.0002, beta_1 = 0.5 )
  expect_equal( as.numeric( optimizer$learning_rate$numpy() ), 0.0002, tolerance = 1e-7 )

  optimizer <- keras::optimizer_rmsprop( learning_rate = 0.00005 )
  expect_equal( as.numeric( optimizer$learning_rate$numpy() ), 0.00005, tolerance = 1e-9 )
} )

test_that( "no package code calls an optimizer with the removed `lr` argument", {
  ns <- asNamespace( "ANTsRNet" )

  sourceOf <- function( x )
    {
    if( is.function( x ) )
      {
      return( paste( deparse( x ), collapse = "\n" ) )
      }
    if( inherits( x, "R6ClassGenerator" ) )
      {
      methods <- c( x$public_methods, x$private_methods, x$active )
      return( paste( vapply( methods, function( m ) paste( deparse( m ), collapse = "\n" ),
        character( 1 ) ), collapse = "\n" ) )
      }
    ""
    }

  offenders <- Filter( function( name ) {
    grepl( "optimizer_[a-z_]+\\(\\s*lr\\s*=", sourceOf( get( name, envir = ns ) ) )
    }, ls( ns, all.names = TRUE ) )

  expect_identical( offenders, character( 0 ) )
} )
