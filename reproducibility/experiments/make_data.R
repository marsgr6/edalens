# Public datasets that ship with R (no download), as CSV. Usage: Rscript make_data.R DIR
out <- commandArgs(TRUE)[1]; dir.create(out, showWarnings = FALSE, recursive = TRUE)
w <- function(d, n) write.csv(d, file.path(out, paste0(n, ".csv")), row.names = FALSE, na = "", quote = FALSE)
monthly <- function(...) { l <- list(...); s <- l[[1]]
  y <- floor(time(s) + 1e-6); data.frame(date = sprintf("%d-%02d-01", as.integer(y), as.integer(cycle(s))), lapply(l, as.numeric)) }
w(penguins, "penguins"); w(iris, "iris"); w(ToothGrowth, "toothgrowth"); w(MASS::quine, "quine"); w(faithful, "faithful"); w(sleep, "sleep")
h <- as.data.frame(HairEyeColor); w(h[rep(seq_len(nrow(h)), h$Freq), c("Hair", "Eye", "Sex")], "haireye")
w(monthly(co2 = co2), "co2"); w(monthly(passengers = AirPassengers), "airpassengers"); w(monthly(temp = nottem), "nottem")
w(monthly(male = mdeaths, female = fdeaths), "lungdeaths")
a <- airquality; w(data.frame(date = sprintf("1973-%02d-%02d", a$Month, a$Day), temp = a$Temp, wind = a$Wind), "airquality")
