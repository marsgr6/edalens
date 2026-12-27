# Reference values from R, by functions that share no code with EDALens or SciPy.
# Usage: CMP_RLIB=... Rscript numerical_reference.R DATA_DIR OUT.csv
.libPaths(c(Sys.getenv("CMP_RLIB"), .libPaths())); library(MASS); suppressMessages(library(forecast))
a <- commandArgs(TRUE); rd <- function(n) read.csv(file.path(a[1], paste0(n, ".csv")), na.strings = "", stringsAsFactors = FALSE)
rows <- list(); add <- function(f, data, q, v, by) { v <- as.numeric(v); rows[[length(rows) + 1]] <<-
  data.frame(func = f, data = data, quantity = if (length(v) > 1) sprintf("%s[%d]", q, seq_along(v)) else q, reference = v, method = by) }

# -- compare: three groups
p <- rd("penguins"); d <- p[!is.na(p$body_mass), ]; d$species <- factor(d$species, levels = unique(d$species)); g <- split(d$body_mass, d$species)
m <- aov(body_mass ~ species, d); s <- summary(m)[[1]]
add("compare", "penguins", "anova F", s$`F value`[1], "aov"); add("compare", "penguins", "anova p", s$`Pr(>F)`[1], "aov")
add("compare", "penguins", "eta2", s$`Sum Sq`[1] / sum(s$`Sum Sq`), "aov")
w <- oneway.test(body_mass ~ species, d); add("compare", "penguins", "welch anova F", w$statistic, "oneway.test"); add("compare", "penguins", "welch anova p", w$p.value, "oneway.test")
t <- TukeyHSD(m)$species
for (i in seq_len(nrow(t))) for (k in 1:4) add("compare", "penguins", paste("tukey", rownames(t)[i], colnames(t)[k]), t[i, k], "TukeyHSD")
k <- kruskal.test(g); add("compare", "penguins", "kruskal H", k$statistic, "kruskal.test"); add("compare", "penguins", "kruskal p", k$p.value, "kruskal.test")
add("compare", "penguins", "epsilon2", (k$statistic - 3 + 1) / (nrow(d) - 3), "formula")
z <- unlist(lapply(g, function(x) abs(x - median(x)))); l <- anova(lm(z ~ rep(names(g), lengths(g))))
add("compare", "penguins", "levene W", l$`F value`[1], "lm on |x - median|"); add("compare", "penguins", "levene p", l$`Pr(>F)`[1], "lm on |x - median|")
for (n in names(g)) { w <- shapiro.test(g[[n]]); add("compare", "penguins", paste("shapiro W", n), w$statistic, "shapiro.test"); add("compare", "penguins", paste("shapiro p", n), w$p.value, "shapiro.test") }
pr <- combn(names(g), 2)
for (i in 1:3) { x <- g[[pr[1, i]]]; y <- g[[pr[2, i]]]; lab <- paste0(pr[2, i], "-", pr[1, i]); w <- t.test(y, x)
  q <- abs(w$statistic) * sqrt(2); se <- w$stderr; h <- qtukey(.95, 3, w$parameter) / sqrt(2) * se
  add("compare", "penguins", paste("games-howell", lab, "lwr"), mean(y) - mean(x) - h, "t.test + qtukey")
  add("compare", "penguins", paste("games-howell", lab, "p"), ptukey(q, 3, w$parameter, lower.tail = FALSE), "t.test + ptukey")
  add("compare", "penguins", paste("rank shift", lab), median(outer(y, x, "-")), "median(outer)")
  ci <- suppressWarnings(wilcox.test(y, x, conf.int = TRUE, conf.level = 1 - .05 / 3, exact = FALSE, correct = FALSE)$conf.int)
  add("compare", "penguins", paste("rank interval", lab, "lwr"), ci[1], "wilcox.test"); add("compare", "penguins", paste("rank interval", lab, "upr"), ci[2], "wilcox.test") }
hp <- pairwise.wilcox.test(d$body_mass, d$species, p.adjust.method = "holm", exact = FALSE)$p.value
add("compare", "penguins", "rank holm p", c(hp[1, 1], hp[2, 1], hp[2, 2]), "pairwise.wilcox.test")
# -- compare: two groups
t2 <- rd("toothgrowth"); x <- t2$len[t2$supp == "VC"]; y <- t2$len[t2$supp == "OJ"]; w <- t.test(x, y)
add("compare", "toothgrowth", "welch t", w$statistic, "t.test"); add("compare", "toothgrowth", "welch p", w$p.value, "t.test")
add("compare", "toothgrowth", "cohen d", (mean(x) - mean(y)) / sqrt((29 * var(x) + 29 * var(y)) / 58), "formula")
w <- suppressWarnings(wilcox.test(x, y, exact = FALSE)); add("compare", "toothgrowth", "mann-whitney U", w$statistic, "wilcox.test"); add("compare", "toothgrowth", "mann-whitney p", w$p.value, "wilcox.test")
add("compare", "toothgrowth", "rank-biserial", 2 * w$statistic / (length(x) * length(y)) - 1, "formula")
w <- t.test(x, y, var.equal = TRUE); add("compare", "toothgrowth", "student t", w$statistic, "t.test"); add("compare", "toothgrowth", "student p", w$p.value, "t.test")
# -- paired
s2 <- rd("sleep"); s2 <- s2[order(s2$group, s2$ID), ]; x <- s2$extra[s2$group == 2]; y <- s2$extra[s2$group == 1]; w <- t.test(x, y, paired = TRUE)
for (v in list(list("difference", w$estimate), list("lwr", w$conf.int[1]), list("upr", w$conf.int[2]), list("p", w$p.value), list("dz", mean(x - y) / sd(x - y))))
  add("paired", "sleep", paste("paired t", v[[1]]), v[[2]], if (v[[1]] == "dz") "formula" else "t.test(paired)")
# -- association
h <- rd("haireye"); for (v in list(c("Hair", "Eye"), c("Sex", "Hair"))) { tb <- table(h[[v[1]]], h[[v[2]]]); w <- chisq.test(tb); n <- paste(v, collapse = "x")
  add("association", "haireye", paste("chi2", n), w$statistic, "chisq.test"); add("association", "haireye", paste("p", n), w$p.value, "chisq.test")
  add("association", "haireye", paste("cramer V", n), sqrt(chisq.test(tb, correct = FALSE)$statistic / sum(tb) / (min(dim(tb)) - 1)), "chisq.test") }
b <- h[h$Eye %in% c("Brown", "Blue"), ]; tb <- table(b$Sex, b$Eye); w <- chisq.test(tb)
add("association", "haireye", "chi2 2x2", w$statistic, "chisq.test (Yates)"); add("association", "haireye", "p 2x2", w$p.value, "chisq.test (Yates)")
# -- correlations
cols <- c("bill_len", "bill_dep", "flipper_len", "body_mass"); cb <- combn(cols, 2)
for (mt in c("pearson", "spearman", "kendall")) for (i in seq_len(ncol(cb))) { w <- cor.test(p[[cb[1, i]]], p[[cb[2, i]]], method = mt, exact = FALSE)
  add("correlations", "penguins", paste(mt, "r", cb[1, i], cb[2, i]), w$estimate, "cor.test"); add("correlations", "penguins", paste(mt, "p", cb[1, i], cb[2, i]), w$p.value, "cor.test") }
# -- pca
r <- rd("iris")[, 1:4]; for (sc in c(TRUE, FALSE)) { pc <- prcomp(r, scale. = sc); n <- if (sc) "scaled" else "unscaled"
  add("pca", "iris", paste(n, "eigenvalue"), pc$sdev^2, "prcomp"); add("pca", "iris", paste(n, "|PC1 score|"), abs(pc$x[1:5, 1]), "prcomp")
  add("pca", "iris", paste(n, "|loading|"), abs(as.vector(cor(r, pc$x))), "prcomp + cor") }
# -- fit_distribution
x <- p$body_mass[!is.na(p$body_mass)] / 1000; nm <- c(Normal = "normal", `Log-normal` = "lognormal", Gamma = "gamma", Weibull = "weibull", Exponential = "exponential")
for (n in names(nm)) { f <- suppressWarnings(fitdistr(x, nm[[n]])); add("fit_distribution", "penguins", paste("AIC", n), 2 * length(f$estimate) - 2 * f$loglik, "MASS::fitdistr") }
f <- fitdistr(x, "normal")$estimate; add("fit_distribution", "penguins", "KS D Normal", suppressWarnings(ks.test(x, "pnorm", f[1], f[2]))$statistic, "ks.test")
f <- suppressWarnings(fitdistr(x, "gamma"))$estimate; add("fit_distribution", "penguins", "KS D Gamma", suppressWarnings(ks.test(x, "pgamma", f[1], f[2]))$statistic, "ks.test")
q <- rd("quine")$Days; f <- fitdistr(q, "Poisson"); add("fit_distribution", "quine", "AIC Poisson", 2 - 2 * f$loglik, "MASS::fitdistr")
f <- suppressWarnings(fitdistr(q, "negative binomial")); add("fit_distribution", "quine", "AIC Negative binomial", 4 - 2 * f$loglik, "MASS::fitdistr")
# -- time series
c2 <- rd("co2")$co2; dc <- decompose(ts(c2, frequency = 12))
add("decompose", "co2", "trend", dc$trend[c(7, 100, 300, 462)], "stats::decompose"); add("decompose", "co2", "seasonal", dc$seasonal[1:12], "stats::decompose")
add("decompose", "co2", "acf lag", acf(c2, 24, plot = FALSE)$acf[2:25], "acf"); add("decompose", "co2", "pacf lag", pacf(c2, 24, plot = FALSE)$acf[1:24], "pacf")
day <- as.numeric(as.Date(rd("co2")$date)); day <- day - day[1]; m <- lm(c2 ~ day); s <- summary(m); q <- summary(lm(c2 ~ day + I(day^2)))
add("trend", "co2", "slope per day", coef(m)[2], "lm"); add("trend", "co2", "R2 linear", s$r.squared, "lm"); add("trend", "co2", "R2 quadratic", q$r.squared, "lm")
lw <- lowess(day, c2, f = .3, iter = 3, delta = .01 * diff(range(day)))$y; add("trend", "co2", "lowess", lw[c(1, 100, 234, 468)], "lowess")
nt <- rd("nottem")$temp; dn <- as.numeric(as.Date(rd("nottem")$date)); add("trend", "nottem", "slope p", summary(lm(nt ~ dn))$coefficients[2, 4], "lm")
for (n in c("airpassengers", "co2")) { y <- ts(rd(n)[[2]], frequency = 12); e <- ets(y, model = "AAA", damped = TRUE); f <- forecast(e, 12, level = 95)
  add("forecast", n, "ets mean", f$mean, "forecast::ets"); add("forecast", n, "ets lower", f$lower, "forecast::ets")
  f <- forecast(Arima(y, c(1, 1, 1), c(1, 1, 1)), 12, level = 95); add("forecast", n, "sarima mean", f$mean, "forecast::Arima"); add("forecast", n, "sarima lower", f$lower, "forecast::Arima") }
write.csv(do.call(rbind, rows), a[2], row.names = FALSE); cat(sum(sapply(rows, nrow)), "reference values\n")
