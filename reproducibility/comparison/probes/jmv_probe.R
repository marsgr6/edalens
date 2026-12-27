# jamovi's analyses as an R package: the ANOVA with its options, and the code for it.
.libPaths(c(Sys.getenv("CMP_RLIB"), .libPaths()))
d <- read.csv(commandArgs(TRUE)[1]); d$group <- factor(d$group)
r <- jmv::ANOVA(data = d, dep = "score", factors = "group", effectSize = c("eta", "omega"),
                homo = TRUE, norm = TRUE, postHoc = ~ group, postHocCorr = "tukey")
print(r)
cat("\nversion:", as.character(packageVersion("jmv")), "\n")
f <- getNamespaceExports("jmv"); f <- f[!grepl("Class|Options|Results|Base", f)]
cat("analyses:", sort(f), "\n")
cat("time series analyses:", f[grepl("time|arima|forecast|decomp|season", f, ignore.case = TRUE)], "\n")
