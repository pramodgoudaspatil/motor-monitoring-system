MOTOR MONITORING DEPLOYMENT FILES

Files:
- app.py: Streamlit dashboard (six sections, existing 10-feature model)
- sensor_api.py: Flask receiver; stores every ESP32 reading in Supabase
- requirements.txt: Python dependencies
- Procfile / render.yaml: receiver deployment configuration
- supabase_schema.sql: creates the persistent readings table

IMPORTANT FILES YOU MUST ADD FROM YOUR EXISTING COLAB PROJECT:
- motor_fault_detection_extra_trees.pkl
- updated_motor_sensor_readings_v4.csv

Do not retrain the model. Keep the model and CSV in the same folder as app.py.

Secrets to configure in the hosting dashboard (never commit them to GitHub):
- SUPABASE_URL
- SUPABASE_KEY (Supabase service-role key; secret)

The ESP32 endpoint will be:
https://YOUR-RECEIVER-HOST/sensor

The receiver health check will be:
https://YOUR-RECEIVER-HOST/health

The Streamlit dashboard needs the same SUPABASE_URL and SUPABASE_KEY secrets.
The app refreshes every second while open. The Supabase table stores history.

This is a deployment starter bundle, not yet a live deployment. Hosting accounts,
Supabase table setup, environment secrets, and the ESP32 URL still need configuration.
