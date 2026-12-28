# ============================================================
# 機器學習自主資料分析｜乳癌良惡性分類：七種模型比較
# WDBC 資料：569 筆、30 項特徵、B/M 兩類
# 教學用途，非臨床診斷工具
# ============================================================
# 第一次使用才需要安裝套件：
# install.packages(c("MASS", "e1071", "rpart", "randomForest", "nnet"))
# 在 RStudio 開啟本檔，執行 Source；若跳出視窗，選擇乳癌 CSV。

required <- c("MASS", "e1071", "rpart", "randomForest", "nnet")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  stop("缺少套件：", paste(missing, collapse = ", "),
       "\n請先執行 install.packages(c(", paste(shQuote(missing), collapse = ", "), "))")
}

# 1. 讀取資料 ------------------------------------------------
# 優先讀取期中作業的 CSV；找不到時用視窗選擇。
candidates <- c("HW01_Breast_Cancer_Data.csv",
                "HW01_Breast_Cancer_Data(1).csv",
                "data/real_data.csv", "data/wdbc.csv")
file_in <- candidates[file.exists(candidates)][1]
if (is.na(file_in)) file_in <- file.choose()
raw <- read.csv(file_in, check.names = TRUE, stringsAsFactors = FALSE,
                na.strings = c("", "NA", "?"), fileEncoding = "UTF-8-BOM")
if (!"Class" %in% names(raw)) stop("資料缺少 Class 欄，請確認選到乳癌資料。")
raw$Class <- factor(toupper(trimws(as.character(raw$Class))), levels = c("B", "M"))
if (anyNA(raw$Class)) stop("Class 必須是 B（良性）或 M（惡性）。")
# 不使用識別碼作為預測特徵
exclude <- c("class", "id", "patientid", "patient_id", "sample_id")
x_df <- raw[, !tolower(names(raw)) %in% exclude, drop = FALSE]
if (nrow(raw) != 569L || ncol(x_df) != 30L ||
    !all(vapply(x_df, is.numeric, logical(1))) ||
    !identical(as.integer(table(raw$Class)), c(357L, 212L))) {
  stop("資料規格與期中 WDBC 不符，預期 569 筆（B 357、M 212）及 30 個數值特徵。")
}
X <- as.matrix(x_df)
out_dir <- file.path(dirname(normalizePath(file_in)), "Final_Breast_Cancer_Results")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
if (!dir.exists(out_dir)) stop("無法建立結果資料夾：", out_dir)

cat("Data:", normalizePath(file_in), "\n")
cat("資料規格：", nrow(X), "筆，", ncol(X), "個特徵\n")
print(table(raw$Class))
cat("缺失值：", sum(is.na(X)), "\n")

# 2. 分層抽樣：與期中相同的亂數種子及切分邏輯 -----------------
# 每個模型使用完全相同的訓練集和測試集。
set.seed(20261018)
train_idx <- unlist(lapply(split(seq_len(nrow(raw)), raw$Class), function(ii) {
  sample(ii, size = floor(length(ii) * 0.8))
}), use.names = FALSE)
test_idx <- setdiff(seq_len(nrow(raw)), train_idx)
train_y <- raw$Class[train_idx]
test_y <- raw$Class[test_idx]
X_train <- X[train_idx, , drop = FALSE]
X_test <- X[test_idx, , drop = FALSE]
cat("訓練集：", length(train_idx), "；測試集：", length(test_idx), "\n")
print(rbind(Train = table(train_y), Test = table(test_y)))
stopifnot(length(train_idx) == 454L, length(test_idx) == 115L)

# 3. 訓練集前處理與 PCA ---------------------------------------
# 僅使用訓練資料估計中位數、篩選常數、標準化與 PCA。
for (j in seq_len(ncol(X_train))) {
  med <- median(X_train[, j], na.rm = TRUE)
  if (!is.finite(med)) stop("訓練集有全缺失欄位。")
  X_train[is.na(X_train[, j]), j] <- med
  X_test[is.na(X_test[, j]), j] <- med
}
v <- apply(X_train, 2, var)
keep <- which(is.finite(v) & v > 1e-10)
X_train <- X_train[, keep, drop = FALSE]
X_test <- X_test[, keep, drop = FALSE]
stopifnot(ncol(X_train) >= 5L)

pca <- prcomp(X_train, center = TRUE, scale. = TRUE)
k <- 5L
ratio <- pca$sdev^2 / sum(pca$sdev^2)
train_PC <- as.data.frame(pca$x[, seq_len(k), drop = FALSE])
test_PC <- as.data.frame(predict(pca, newdata = X_test)[, seq_len(k), drop = FALSE])
names(train_PC) <- names(test_PC) <- paste0("PC", seq_len(k))
train_dat <- data.frame(Class = train_y, train_PC)
test_dat <- data.frame(Class = test_y, test_PC)
cat("前 5 個主成分累積解釋變異：", round(100 * sum(ratio[1:k]), 2), "%\n")

# 4. 建立七種分類模型 ----------------------------------------
# 公平比較：所有模型使用相同的 5 個 PC。
# 本次使用事先設定的參數，不依測試集結果調參；
# 因此比較的是這些設定下的表現，而非每個模型的最佳可能表現。
set.seed(20261228)
lda_fit <- MASS::lda(Class ~ ., data = train_dat)
qda_fit <- MASS::qda(Class ~ ., data = train_dat)

# probability=TRUE 使 SVM 可以輸出用於 ROC/AUC 的連續分數。
svm_linear <- e1071::svm(Class ~ ., data = train_dat,
                         kernel = "linear", cost = 1,
                         scale = TRUE, probability = TRUE)
svm_rbf <- e1071::svm(Class ~ ., data = train_dat,
                      kernel = "radial", cost = 1, gamma = 1/k,
                      scale = TRUE, probability = TRUE)

# 新增一：Decision Tree（分類樹）
tree_fit <- rpart::rpart(Class ~ ., data = train_dat, method = "class",
                         control = rpart::rpart.control(cp = 0.01,
                                                         minsplit = 20, xval = 0))

# 新增二：Random Forest
set.seed(20261228)
rf_fit <- randomForest::randomForest(Class ~ ., data = train_dat,
                                      ntree = 500, mtry = 2,
                                      importance = TRUE)

# 新增三：ANN（單一隱藏層，5 個神經元）
# ANN 另外使用訓練集 PC 的平均數與標準差做縮放。
pc_mu <- vapply(train_PC, mean, numeric(1))
pc_sd <- vapply(train_PC, sd, numeric(1))
ann_train <- data.frame(Class = train_y,
                        as.data.frame(scale(train_PC, center = pc_mu, scale = pc_sd)))
ann_test <- as.data.frame(scale(test_PC, center = pc_mu, scale = pc_sd))
set.seed(20261228)
ann_fit <- nnet::nnet(Class ~ ., data = ann_train, size = 5,
                       decay = 0.01, maxit = 1000, trace = FALSE)
if (ann_fit$convergence != 0) warning("ANN 可能未達收斂，請保留此限制。")

# 5. 測試集分類與惡性分數 ------------------------------------
# M 為陽性；Accuracy 等使用各模型的預設分類規則。
# AUC 使用連續的 M 分數，不是用 0/1 的分類結果。
lda_pred <- predict(lda_fit, newdata = test_PC)
qda_pred <- predict(qda_fit, newdata = test_PC)
lin_score <- predict(svm_linear, newdata = test_PC, probability = TRUE)
rbf_score <- predict(svm_rbf, newdata = test_PC, probability = TRUE)
ann_score <- as.numeric(predict(ann_fit, newdata = ann_test, type = "raw"))

predictions <- list(
  LDA = lda_pred$class,
  QDA = qda_pred$class,
  Linear_SVM = predict(svm_linear, newdata = test_PC),
  RBF_SVM = predict(svm_rbf, newdata = test_PC),
  Decision_Tree = predict(tree_fit, newdata = test_PC, type = "class"),
  Random_Forest = predict(rf_fit, newdata = test_PC, type = "response"),
  ANN = predict(ann_fit, newdata = ann_test, type = "class")
)
scores <- list(
  LDA = lda_pred$posterior[, "M"],
  QDA = qda_pred$posterior[, "M"],
  Linear_SVM = attr(lin_score, "probabilities")[, "M"],
  RBF_SVM = attr(rbf_score, "probabilities")[, "M"],
  Decision_Tree = predict(tree_fit, newdata = test_PC, type = "prob")[, "M"],
  Random_Forest = predict(rf_fit, newdata = test_PC, type = "prob")[, "M"],
  ANN = ann_score
)
stopifnot(identical(names(predictions), names(scores)))
for (nm in names(scores)) {
  stopifnot(length(scores[[nm]]) == length(test_y), all(is.finite(scores[[nm]])),
            length(predictions[[nm]]) == length(test_y),
            all(as.character(predictions[[nm]]) %in% c("B", "M")))
}

# 6. 計算評估指標 --------------------------------------------
# AUC = Mann–Whitney 排名統計量，對同分使用平均排名。
auc_rank <- function(actual, score) {
  pos <- actual == "M"
  n1 <- sum(pos); n0 <- sum(!pos)
  (sum(rank(score, ties.method = "average")[pos]) - n1*(n1+1)/2) / (n1*n0)
}
safe_div <- function(a, b) if (b == 0) NA_real_ else a/b
metrics <- function(actual, predicted, score) {
  actual <- as.character(actual)
  predicted <- as.character(predicted)
  TP <- sum(actual == "M" & predicted == "M")
  FN <- sum(actual == "M" & predicted == "B")
  TN <- sum(actual == "B" & predicted == "B")
  FP <- sum(actual == "B" & predicted == "M")
  c(Accuracy = safe_div(TP+TN, TP+TN+FP+FN),
    Sensitivity = safe_div(TP, TP+FN),
    Specificity = safe_div(TN, TN+FP),
    Precision = safe_div(TP, TP+FP),
    F1 = safe_div(2*TP, 2*TP+FP+FN),
    AUC = auc_rank(actual, score),
    TN = TN, FP = FP, FN = FN, TP = TP)
}
model_names <- names(predictions)
met <- do.call(rbind, lapply(model_names, function(nm) {
  metrics(test_y, predictions[[nm]], scores[[nm]])
}))
score_tbl <- data.frame(Model = model_names, met, row.names = NULL)
cat("\n===== 七種模型的測試集表現 =====\n")
print(score_tbl, row.names = FALSE, digits = 4)

# 7. 匯出數值結果 --------------------------------------------
write.csv(score_tbl, file.path(out_dir, "model_comparison.csv"), row.names = FALSE)
write.csv(score_tbl[, c("Model", "TN", "FP", "FN", "TP")],
          file.path(out_dir, "confusion_matrices.csv"), row.names = FALSE)
write.csv(data.frame(PC = seq_along(ratio), Variance = ratio,
                     Cumulative = cumsum(ratio)),
          file.path(out_dir, "PCA_explained_variance.csv"), row.names = FALSE)
pred_tbl <- data.frame(RowID = test_idx, Actual = as.character(test_y))
for (nm in model_names) {
  pred_tbl[[paste0(nm, "_class")]] <- as.character(predictions[[nm]])
  pred_tbl[[paste0(nm, "_score_M")]] <- scores[[nm]]
}
write.csv(pred_tbl, file.path(out_dir, "test_predictions.csv"), row.names = FALSE)

# 8. 匯出圖表（英文標籤，避免 Mac 字體相容問題） ---------------
labels <- c("LDA", "QDA", "Linear SVM", "RBF SVM", "Decision Tree", "Random Forest", "ANN")
colors <- c("#447c97", "#b86e50", "#699b76", "#8b77a8", "#b49a57", "#245c50", "#c16385")
plot_png <- function(name, draw, width = 1200, height = 800) {
  png(file.path(out_dir, name), width = width, height = height, res = 120)
  on.exit(dev.off())
  draw()
}
plot_png("01_pca_projection.png", function() {
  plot(train_PC$PC1, train_PC$PC2, pch = 19, cex = 0.8,
       col = ifelse(train_y == "M", "#b86e50", "#447c97"),
       xlab = "PC1", ylab = "PC2", main = "Training data: PCA projection")
  legend("topright", legend = c("Benign", "Malignant"), pch = 19,
         col = c("#447c97", "#b86e50"), bty = "n")
})
plot_png("02_model_metrics.png", function() {
  par(mar = c(8, 5, 4, 2))
  barplot(t(as.matrix(score_tbl[, c("Accuracy", "Sensitivity", "Specificity", "F1", "AUC")])),
          beside = TRUE, ylim = c(0, 1.15), names.arg = labels,
          las = 2, cex.names = 0.85,
          col = c("#245c50", "#b86e50", "#447c97", "#8b77a8", "#b49a57"),
          ylab = "Metric value", main = "Seven classifiers: held-out test set")
  legend("top", legend = c("Accuracy", "Sensitivity", "Specificity", "F1", "AUC"),
         fill = c("#245c50", "#b86e50", "#447c97", "#8b77a8", "#b49a57"),
         horiz = TRUE, bty = "n", cex = 0.8)
})
plot_png("03_false_negatives.png", function() {
  par(mar = c(8, 5, 4, 2))
  bp <- barplot(score_tbl$FN, names.arg = labels, las = 2,
                cex.names = 0.85, col = colors,
                ylim = c(0, max(score_tbl$FN) + 2),
                ylab = "False negatives (count)", main = "Malignant samples misclassified as benign")
  text(bp, score_tbl$FN, labels = score_tbl$FN, pos = 3)
})
# ROC 曲線：每次同分的樣本一起納入，從 (0,0) 到 (1,1)。
roc_points <- function(actual, score) {
  o <- order(score, decreasing = TRUE)
  pos <- actual[o] == "M"
  ends <- which(!duplicated(score[o], fromLast = TRUE))
  data.frame(FPR = c(0, cumsum(!pos)[ends] / sum(!pos)),
             TPR = c(0, cumsum(pos)[ends] / sum(pos)))
}
plot_png("04_ROC_curves.png", function() {
  plot(0:1, 0:1, type = "n", xlab = "False positive rate",
       ylab = "True positive rate", main = "ROC curves on held-out test set", asp = 1)
  abline(0, 1, col = "grey70", lty = 2)
  for (i in seq_along(model_names)) {
    pts <- roc_points(test_y, scores[[model_names[i]]])
    lines(pts$FPR, pts$TPR, col = colors[i], lwd = 2)
  }
  legend("bottomright", legend = sprintf("%s (AUC %.3f)", labels, score_tbl$AUC),
         col = colors, lwd = 2, bty = "n", cex = 0.82)
})

# 9. 保存分析摘要 --------------------------------------------
report <- capture.output({
  cat("WDBC breast cancer classification - independent project\n")
  cat("Data source: UCI Breast Cancer Wisconsin (Diagnostic)\n")
  cat("Sample size:", nrow(raw), " Train:", length(train_idx),
      " Test:", length(test_idx), "\n")
  cat("First five PC variance (%):", round(100 * sum(ratio[1:k]), 2), "\n")
  print(rbind(Train = table(train_y), Test = table(test_y)))
  print(score_tbl, row.names = FALSE, digits = 4)
  cat("\nFixed model settings: SVM cost=1, RBF gamma=0.2; tree cp=0.01;",
      "RF ntree=500 mtry=2; ANN size=5 decay=0.01.\n")
  cat("ANN convergence:", ann_fit$convergence, "(0 indicates convergence)\n")
  cat("Limitations: one stratified split, fixed settings without tuning,",
      "no external validation; not a clinical diagnostic model.\n")
  cat("The same prior test split was reused for comparison;",
      "this is an exploratory extension, not independent confirmation.\n")
  print(sessionInfo())
})
writeLines(report, file.path(out_dir, "analysis_summary.txt"), useBytes = TRUE)
cat("\n分析完成！成果資料夾：", normalizePath(out_dir), "\n")
