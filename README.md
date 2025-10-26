# My YOLOv8 Training Plan

This workflow is designed to be safe from Google Colab disconnects.

## ON YOUR FIRST RUN:
1.  Open a new Colab notebook (with T4 GPU).
2.  Run **Cell 1** (Setup).
3.  Run **Cell 2** (Download Dataset). (Remember to add your API key!)
4.  Run **Cell 3** (Start NEW Training). This will start training and save all progress to Google Drive.
5.  Wait for it to finish (it will take ~1.5 hours for the 10% run).

## IF YOU GET DISCONNECTED (or want to stop and continue later):
1.  Reconnect to Colab (with T4 GPU).
2.  Run **Cell 1** (Setup).
3.  Run **Cell 2** (Download Dataset).
4.  Run **Cell 4** (RESUME Training). This will load your progress from Google Drive and continue where it left off.

## WHEN TRAINING IS FINISHED:
1.  Run **Cell 5** (Validate & Test) to see your model's score and test it on an image.
2.  Go to your Google Drive.
3.  Navigate to: `MyDrive/YOLOv8_Training_Runs/drone_test_10pct/weights/`
4.  Download the **`best.pt`** file. This is your final, trained model.
5.  Save this `best.pt` file in a new folder on your computer and use it with `run_in_vscode.py`.