# Data Fetching instructions

## Get Saved Data from Google Drive
**NOTE :** This is an incubation feature and not ready to deploy yet as authentification requires human interaction. Will be fixed in later versions.
---
### Setup

1. Make sure you have the OAuth Access File saved locally under ```~/oauth_credentials.json``` as it is the default path in the program.  
2. Make sure your Google Account is listed as a *test user* for the app. Contact the developers if not.
3. Download required packages :
```bash
cd team-7/
pip install milestone2/model/requirements.txt
```
### Running the cloud service
You can run the default command :
```bash
python milestone2/model/cloud_storage.py --actions download 
```
Data will be found under ```milestone2/model/data```  and artifcat under ```milestone2/service/artifacts```

If you want a specific download location :
```bash
python milestone2/model/cloud_storage.py --actions download --data_path <your/path/to/save/data> --model_path <your/path/to/save/model>
```

If its the first time running the program you will be prompted to authenticate using your google account.
If you are on a machine with a **browser access**, you will be automatically redirected.
If you are on a headless terminal, you will be prompted with the following output :
```
======================================================================
MANUAL AUTHENTICATION REQUIRED (No browser available)
======================================================================

Please follow these steps:
1. Visit this URL in any browser (on any computer):

https://accounts.google.com/o/oauth2/auth?response_type=code&client_id=767642273125-iauf6g14r185dl6h8fmbngehb5lobj61.apps.googleusercontent.com&redirect_uri=http%3A%2F%2Flocalhost%3A36739%2F&scope=https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive&state=X4gLkwdA19FG681uEmH1fMRTG7YlC9&prompt=consent&access_type=offline

2. After authorizing, you'll be redirected to a URL
3. Copy the ENTIRE redirect URL and paste it below
======================================================================

Paste the full redirect URL here:
```

This should be only done once, running the program afterwards should be seamless.

## User and movie data fetching
We can reuse ```data_fetching.py``` to
1. Recreate data parquets for training (existing data)
2. Get new data for evaluation/testing

The script takes some time to run, we use the ```nohup``` command to run it in background.
To refresh training data use :  
```bash
nohup python3 milestone2/model/data_fetching.py > milestone2/model/output.log 2>&1 &
```
If you want to upload those files to the cloud add the ```--save_to_drive``` argument after the scriptname.

For Evaluation data fetching, we define the following arguments :
- ```--split``` Specifies whether we use ```train``` or ```test``` splits
- ```--end_date``` : Specifies the **exclusive** day cutoff to fetch the stream in YYYY-MM-DD format (default is today)
- ```--start_date``` : Specifies the **inclusive** date timestamp to begin fetching the stream in YYYY-MM-DD format (defaut is fetching the stream from its beginning)
- ```--save_to_drive``` : Specifies the program to save the new data to the drive
In short, you can run the program as follows :
``` bash
nohup python3 milestone2/model/data_fetching.py --split test --end_date 2025-10-20 --start_date 2025-10-18 --save_to_drive > milestone2/model/output.log 2>&1 &
```
## Data Cleanup

The data cleanup script processes and cleans the merged movie/user/event data to prepare it for model training.

### What it does

1. **Cleans missing values**: Fills missing data with appropriate defaults (mode for categorical, empty strings for text)
2. **Fixes data types**: Converts columns to proper numeric/boolean/datetime types
3. **Processes features**: 
   - Converts list columns to proper list format
   - One-hot encodes categorical features (gender, occupation, language, status)
   - Adds a profit column (revenue - budget)
4. **Outputs clean data**: Saves both `.parquet` and `.csv` versions

### Usage

#### Option 1: Use default paths (recommended)

The script will automatically use:
- **Input**: `data/Test/merged_data_test_2025-10-18.parquet`
- **Output**: `data/Test/`

**Windows:**
```bash
cd milestone2/model
run_data_cleanup.bat
```

**Linux/Mac:**
```bash
cd milestone2/model
./run_data_cleanup.sh
```

**Python directly:**
```bash
cd milestone2/model
python data_cleanup.py
```

#### Option 2: Custom input path

Specify a custom input file (still outputs to Test directory):

**Windows:**
```bash
cd milestone2/model
run_data_cleanup.bat data\Train\merged_data.parquet
```

**Linux/Mac:**
```bash
cd milestone2/model
./run_data_cleanup.sh data/Train/merged_data.parquet
```

#### Option 3: Custom input and output paths

**Windows:**
```bash
cd milestone2/model
run_data_cleanup.bat data\Train\merged_data.parquet data\Train
```

**Linux/Mac:**
```bash
cd milestone2/model
./run_data_cleanup.sh data/Train/merged_data.parquet data/Train
```

### Output

The script creates two files in the output directory:
- `clean_data.parquet` (efficient binary format)
- `clean_data.csv` (human-readable format)

### Requirements

Required Python packages (should already be in requirements.txt):
```bash
pip install pandas numpy pyarrow
```

### Troubleshooting

- **"Input file not found"**: Make sure the input parquet file exists at the specified path. Check that you've run the data merging step first.
- **"Module not found"**: Install the requirements: `pip install -r requirements.txt`
- **Permission denied (Linux/Mac)**: Make the script executable: `chmod +x run_data_cleanup.sh`