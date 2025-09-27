# Data Fetching instructions

The data fetching takes some time, to run in background without killing process, run the script as follows :
```bash
nohup python3 milestone1/model/data_fetching.py > milestone1/model/output.log 2>&1 &
```
For data cleaning, ```data_cleaning.ipynb``` must be ran on colab with the user changing the filepaths with his own for the required merged csv file.