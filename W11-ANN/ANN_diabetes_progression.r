# 糖尿病病程進展：Linear Regression vs. ANN
# 對照「02_糖尿病病程進展.pdf」：Train / Validation / Test = 60 / 20 / 20
# 請將本檔與 diabetes_progression.csv 放在 RStudio 工作目錄下。
# 如尚未安裝 nnet，執行 install.packages("nnet")

if (!requireNamespace("nnet", quietly = TRUE)) {
  stop("請先安裝 nnet：install.packages('nnet')")
}
set.seed(20261123)
out_dir <- "ANN_Diabetes_Results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

setwd("C://Users//USER//Downloads//02_糖尿病病程進展")
# TODO 1：讀取與初步探索
file_path <- "diabetes_progression.csv"
if (!file.exists(file_path)) stop("找不到 CSV，請確認工作目錄：", getwd())
diabetes <- read.csv(file_path)
xvars <- c("age", "sex", "bmi", "bp", paste0("s", 1:6))
needed <- c("sample_id", xvars, "progression")
stopifnot(all(needed %in% names(diabetes)))
if (anyNA(diabetes[needed])) stop("資料包含缺失值，請先處理")
data <- diabetes[, c(xvars, "progression")]
n <- nrow(data)
cat("樣本數：", n, "\n")
print(summary(data$progression))

png(file.path(out_dir, "EDA_progression_BMI.png"), width = 1100, height = 480)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1))
hist(data$progression, breaks = 20, main = "Disease progression distribution",
     xlab = "Progression (Y)", col = "lightblue", border = "white")
plot(data$bmi, data$progression, pch = 16, col = "#3387B899",
     xlab = "BMI", ylab = "Progression (Y)", main = "BMI vs. progression")
abline(lm(progression ~ bmi, data = data), col = "red", lwd = 2)
dev.off()

# 依講義：60% Train、20% Validation、20% Test；先切割，後標準化
ids <- sample.int(n)
n_train <- floor(0.6 * n)
n_valid <- floor(0.2 * n)
train_id <- ids[seq_len(n_train)]
valid_id <- ids[seq.int(n_train + 1, n_train + n_valid)]
test_id <- ids[seq.int(n_train + n_valid + 1, n)]
train <- data[train_id, , drop = FALSE]
valid <- data[valid_id, , drop = FALSE]
test <- data[test_id, , drop = FALSE]
cat("Train / Validation / Test：", nrow(train), "/", nrow(valid), "/", nrow(test), "\n")

# 線性迴歸基準模型：原始 Y、原始 X
model_lm <- lm(progression ~ ., data = train)
pred_lm_valid <- as.numeric(predict(model_lm, newdata = valid))
rmse <- function(y, pred) sqrt(mean((y - pred)^2))
cat("Linear Regression validation RMSE：", rmse(valid$progression, pred_lm_valid), "\n")

# TODO 2：只用 Train 估計 X、Y 標準化參數
# sex 的 1/2 是類別編碼；這裡使用 0/1 等價的二元表示並一同縮放。
scale_params <- function(train_data) {
  x_mu <- sapply(train_data[xvars], mean)
  x_sd <- sapply(train_data[xvars], sd)
  if (any(x_sd == 0)) stop("某預測變數的訓練集標準差為 0")
  y_mu <- mean(train_data$progression)
  y_sd <- sd(train_data$progression)
  list(x_mu = x_mu, x_sd = x_sd, y_mu = y_mu, y_sd = y_sd)
}
make_scaled <- function(d, p, with_y = TRUE) {
  z <- d[, xvars, drop = FALSE]
  for (v in xvars) z[[v]] <- (z[[v]] - p$x_mu[[v]]) / p$x_sd[[v]]
  if (with_y) z$progression <- (d$progression - p$y_mu) / p$y_sd
  z
}
p_train <- scale_params(train)
train_nn <- make_scaled(train, p_train)
valid_x <- make_scaled(valid, p_train, with_y = FALSE)

# TODO 3：不同隱藏神經元數，僅使用 Validation RMSE 選擇 ANN
sizes <- c(3, 6, 10)
validation_results <- data.frame(size = sizes, Validation_RMSE = NA_real_, Convergence = NA_integer_)
for (i in seq_along(sizes)) {
  fit <- nnet::nnet(progression ~ ., data = train_nn, size = sizes[i],
                    linout = TRUE, decay = 0.01, maxit = 900,
                    MaxNWts = 2000, trace = FALSE)
  pred_z <- as.numeric(predict(fit, newdata = valid_x, type = "raw"))
  pred <- pred_z * p_train$y_sd + p_train$y_mu
  validation_results$Validation_RMSE[i] <- rmse(valid$progression, pred)
  validation_results$Convergence[i] <- fit$convergence
}
print(validation_results)
write.csv(validation_results, file.path(out_dir, "validation_ann_sizes.csv"), row.names = FALSE)
best_size <- validation_results$size[which.min(validation_results$Validation_RMSE)]
cat("Validation 選出的 ANN size：", best_size, "\n")

# TODO 4-5：合併 Train + Validation，重新估計兩個最終模型
trainval <- rbind(train, valid)
final_lm <- lm(progression ~ ., data = trainval)
# 標準化參數重新根據 Train+Val 計算，仍完全不使用 Test
p_final <- scale_params(trainval)
trainval_nn <- make_scaled(trainval, p_final)
test_x <- make_scaled(test, p_final, with_y = FALSE)
final_ann <- nnet::nnet(progression ~ ., data = trainval_nn, size = best_size,
                        linout = TRUE, decay = 0.01, maxit = 900,
                        MaxNWts = 2000, trace = FALSE)

# TODO 6：封存的 Test 最後才用於模型評估
pred_lm <- as.numeric(predict(final_lm, newdata = test))
pred_ann_z <- as.numeric(predict(final_ann, newdata = test_x, type = "raw"))
pred_ann <- pred_ann_z * p_final$y_sd + p_final$y_mu
regression_metrics <- function(truth, pred) {
  c(RMSE = rmse(truth, pred),
    MAE = mean(abs(truth - pred)),
    Test_R2 = 1 - sum((truth - pred)^2) / sum((truth - mean(truth))^2))
}
test_metrics <- rbind(
  Linear_Regression = regression_metrics(test$progression, pred_lm),
  ANN = regression_metrics(test$progression, pred_ann)
)
print(round(test_metrics, 4))
write.csv(data.frame(Model = rownames(test_metrics), test_metrics, row.names = NULL),
          file.path(out_dir, "test_model_comparison.csv"), row.names = FALSE)
write.csv(data.frame(Observed = test$progression, Pred_LM = pred_lm,
                     Pred_ANN = pred_ann, Resid_LM = test$progression - pred_lm,
                     Resid_ANN = test$progression - pred_ann),
          file.path(out_dir, "test_predictions.csv"), row.names = FALSE)

# TODO 7：Observed vs Predicted，兩模型共用相同座標範圍
common_range <- range(c(test$progression, pred_lm, pred_ann))
png(file.path(out_dir, "observed_vs_predicted.png"), width = 1100, height = 500)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1))
for (i in 1:2) {
  pred <- if (i == 1) pred_lm else pred_ann
  model <- if (i == 1) "Linear Regression" else "ANN"
  plot(test$progression, pred, xlim = common_range, ylim = common_range,
       pch = 16, col = "#3387B899", xlab = "Observed Y", ylab = "Predicted Y", main = model)
  abline(a = 0, b = 1, col = "red", lwd = 2)
}
dev.off()

# Residual vs Fitted，兩模型共用相同座標範圍
res_lm <- test$progression - pred_lm
res_ann <- test$progression - pred_ann
fitted_range <- range(c(pred_lm, pred_ann))
resid_range <- range(c(res_lm, res_ann, 0))
png(file.path(out_dir, "residual_vs_fitted.png"), width = 1100, height = 500)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1))
for (i in 1:2) {
  pred <- if (i == 1) pred_lm else pred_ann
  resid <- if (i == 1) res_lm else res_ann
  model <- if (i == 1) "Linear Regression" else "ANN"
  plot(pred, resid, xlim = fitted_range, ylim = resid_range, pch = 16,
       col = "#3387B899", xlab = "Fitted Y", ylab = "Residual (Observed - Fitted)", main = model)
  abline(h = 0, col = "red", lwd = 2)
}
dev.off()

saveRDS(list(final_lm = final_lm, final_ann = final_ann, best_size = best_size,
             validation = validation_results, test_metrics = test_metrics,
             final_scaling = p_final), file.path(out_dir, "models.rds"))
cat("完成！結果存於：", normalizePath(out_dir), "\n")
