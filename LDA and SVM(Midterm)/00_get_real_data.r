# 真實公開資料載入／下載，與隨附合成示範 CSV 分開。
# 本程式需要網路；只有成功才會建立 real_data.csv。

# 乳癌真實資料已完整隨附在 data/wdbc.csv。
# 本檔僅提供再下載原始 UCI 記錄的示範，網路不通時可直接用隨附資料。
setwd("/Users/chiahua/Desktop")
url <- "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
raw <- read.csv(url,header=FALSE,stringsAsFactors=FALSE)
cols <- c("Class",paste0(rep(c("radius","texture","perimeter","area",
   "smoothness","compactness","concavity","concave_points","symmetry",
   "fractal_dimension"),3),"_",rep(c("mean","se","worst"),each=10)))
names(raw) <- c("ID", "Class",cols[-1])
raw <- raw[,setdiff(names(raw),"ID")]
dir.create("data",showWarnings=FALSE)
write.csv(raw,"data/real_data.csv",row.names=FALSE,fileEncoding="UTF-8")
cat("已儲存真實乳癌資料：",nrow(raw),"筆。\n")
