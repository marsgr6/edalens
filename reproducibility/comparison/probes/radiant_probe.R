# Radiant: the functions its interface writes into a report, called outside the interface.
.libPaths(c(Sys.getenv("CMP_RLIB"), .libPaths()))
suppressMessages({library(radiant.data); library(radiant.basics)})
d <- read.csv(commandArgs(TRUE)[1]); d$group <- factor(d$group)
summary(compare_means(d, "group", "score", adjust = "bonf"))
for (p in c("radiant.data", "radiant.basics", "radiant.model")) {
  f <- getNamespaceExports(p)
  cat("\n", p, as.character(packageVersion(p)), "| time series or assumption tests:",
      f[grepl("arima|forecast|decomp|season|levene|shapiro|tukey|anomal", f, ignore.case = TRUE)], "\n")
}
cat("Shiny reports writing code (update_report calls):\n")
for (p in c("radiant.data", "radiant.basics", "radiant.model")) {
  a <- list.files(system.file("app", package = p), "[.]R$", recursive = TRUE, full.names = TRUE)
  n <- sum(sapply(a, function(x) sum(grepl("update_report\\(", readLines(x, warn = FALSE)))))
  cat(" ", p, n, "\n")
}
