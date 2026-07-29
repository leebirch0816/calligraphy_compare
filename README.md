# 名家單字比對工具

這是一個書法單字臨帖比對工具。使用者可上傳自己寫的單字圖片，系統會與名家同字範本進行結構比對，並顯示相似度、疊合圖、差異熱區與臨摹建議。

## 目前字庫

- 天 / 王羲之
- 天 / 顏真卿
- 天 / 柳公權

## 執行方式

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 範例圖片

資料夾中附有一張測試圖片：

```text
sample_uploads/my_tian_upload_for_test.jpg
```

可在頁面中手動上傳測試。

## 新增範本

資料夾格式：

```text
data/<字>/<名家>/<樣本圖>.jpg
```

新增圖片後重新啟動即可讀取。
