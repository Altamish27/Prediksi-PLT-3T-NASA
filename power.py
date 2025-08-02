import pandas as pd
import requests
import os
import json
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Daftar lokasi wilayah 3T
lokasi_list = [
    {"Wilayah": "Nias", "Provinsi": "Sumatera Utara", "Latitude": 1.1666791, "Longitude": 97.9692923},
    {"Wilayah": "Nias Selatan", "Provinsi": "Sumatera Utara", "Latitude": 0.0680552, "Longitude": 98.2622389},
    {"Wilayah": "Nias Utara", "Provinsi": "Sumatera Utara", "Latitude": 1.3747561, "Longitude": 97.1445693},
    {"Wilayah": "Nias Barat", "Provinsi": "Sumatera Utara", "Latitude": 0.8964868, "Longitude": 97.3433268},
    {"Wilayah": "Kepulauan Mentawai", "Provinsi": "Sumatera Barat", "Latitude": -1.3587816, "Longitude": 98.8950051},
    {"Wilayah": "Musi Rawas Utara", "Provinsi": "Sumatera Selatan", "Latitude": -2.7351502, "Longitude": 102.9014652},
    {"Wilayah": "Pesisir Barat", "Provinsi": "Lampung", "Latitude": -5.3669442, "Longitude": 104.1866417},
    {"Wilayah": "Lombok Utara", "Provinsi": "Nusa Tenggara Barat", "Latitude": -8.3572425, "Longitude": 116.1609208},
    {"Wilayah": "Sumba Barat", "Provinsi": "Nusa Tenggara Timur", "Latitude": -9.5857091, "Longitude": 119.4439426},
    {"Wilayah": "Sumba Timur", "Provinsi": "Nusa Tenggara Timur", "Latitude": -9.8342576, "Longitude": 120.2094194},
    {"Wilayah": "Kupang", "Provinsi": "Nusa Tenggara Timur", "Latitude": -10.1632209, "Longitude": 123.6017755},
    {"Wilayah": "Timor Tengah Selatan", "Provinsi": "Nusa Tenggara Timur", "Latitude": -9.8230513, "Longitude": 124.4355953},
    {"Wilayah": "Belu", "Provinsi": "Nusa Tenggara Timur", "Latitude": -9.175972, "Longitude": 124.9163537},
    {"Wilayah": "Alor", "Provinsi": "Nusa Tenggara Timur", "Latitude": -8.2911448, "Longitude": 124.7777164},
    {"Wilayah": "Lembata", "Provinsi": "Nusa Tenggara Timur", "Latitude": -8.3781443, "Longitude": 123.5446266},
    {"Wilayah": "Rote Ndao", "Provinsi": "Nusa Tenggara Timur", "Latitude": -10.6870292, "Longitude": 123.208435},
    {"Wilayah": "Sumba Tengah", "Provinsi": "Nusa Tenggara Timur", "Latitude": -9.5935839, "Longitude": 119.6662771},
    {"Wilayah": "Sumba Barat Daya", "Provinsi": "Nusa Tenggara Timur", "Latitude": -9.537821, "Longitude": 119.1623019},
    {"Wilayah": "Manggarai Timur", "Provinsi": "Nusa Tenggara Timur", "Latitude": -8.5738274, "Longitude": 120.6863591},
    {"Wilayah": "Sabu Raijua", "Provinsi": "Nusa Tenggara Timur", "Latitude": -10.5222314, "Longitude": 121.8884584},
    {"Wilayah": "Malaka", "Provinsi": "Nusa Tenggara Timur", "Latitude": -9.5460166, "Longitude": 124.8763532},
    {"Wilayah": "Donggala", "Provinsi": "Sulawesi Tengah", "Latitude": -1.0478201, "Longitude": 119.6758465},
    {"Wilayah": "Tojo Una-Una", "Provinsi": "Sulawesi Tengah", "Latitude": -1.2131379, "Longitude": 121.6196075},
    {"Wilayah": "Sigi", "Provinsi": "Sulawesi Tengah", "Latitude": -1.3211588, "Longitude": 119.9987265},
    {"Wilayah": "Maluku Tenggara Barat", "Provinsi": "Maluku", "Latitude": -8.3132248, "Longitude": 116.235021},
    {"Wilayah": "Kepulauan Aru", "Provinsi": "Maluku", "Latitude": -6.2281475, "Longitude": 134.4979657},
    {"Wilayah": "Seram Bagian Barat", "Provinsi": "Maluku", "Latitude": -3.1642057, "Longitude": 128.4836558},
    {"Wilayah": "Seram Bagian Timur", "Provinsi": "Maluku", "Latitude": -3.4231586, "Longitude": 130.3910924},
    {"Wilayah": "Maluku Barat Daya", "Provinsi": "Maluku", "Latitude": -7.7867206, "Longitude": 126.2427827},
    {"Wilayah": "Buru Selatan", "Provinsi": "Maluku", "Latitude": -3.4866756, "Longitude": 126.3501528},
    {"Wilayah": "Kepulauan Sula", "Provinsi": "Maluku", "Latitude": -1.8625438, "Longitude": 125.8306468},
    {"Wilayah": "Pulau Taliabu", "Provinsi": "Maluku", "Latitude": -1.8314758, "Longitude": 124.8299791},
    {"Wilayah": "Teluk Wondama", "Provinsi": "Papua Barat", "Latitude": -2.632525, "Longitude": 134.5661466},
    {"Wilayah": "Teluk Bintuni", "Provinsi": "Papua Barat", "Latitude": -2.1138854, "Longitude": 133.5287755},
    {"Wilayah": "Sorong Selatan", "Provinsi": "Papua Barat", "Latitude": -1.6430519, "Longitude": 132.2549526},
    {"Wilayah": "Sorong", "Provinsi": "Papua Barat", "Latitude": -0.8634105, "Longitude": 131.2544805},
    {"Wilayah": "Tambrauw", "Provinsi": "Papua Barat", "Latitude": -0.8501283, "Longitude": 132.7243581},
    {"Wilayah": "Maybrat", "Provinsi": "Papua Barat", "Latitude": -1.4039435, "Longitude": 132.5871495},
    {"Wilayah": "Manokwari Selatan", "Provinsi": "Papua Barat", "Latitude": -1.5250221, "Longitude": 134.0710293},
    {"Wilayah": "Pegunungan Arfak", "Provinsi": "Papua Barat", "Latitude": -1.2611918, "Longitude": 133.6492059},
    {"Wilayah": "Jayawijaya", "Provinsi": "Papua", "Latitude": -4.1152787, "Longitude": 138.9650306},
    {"Wilayah": "Nabire", "Provinsi": "Papua", "Latitude": -3.360285, "Longitude": 135.5023653},
    {"Wilayah": "Paniai", "Provinsi": "Papua", "Latitude": -3.7426381, "Longitude": 136.3778066},
    {"Wilayah": "Puncak Jaya", "Provinsi": "Papua", "Latitude": -4.0786047, "Longitude": 137.1586126},
    {"Wilayah": "Boven Digoel", "Provinsi": "Papua", "Latitude": -6.1058244, "Longitude": 140.3130821},
    {"Wilayah": "Mappi", "Provinsi": "Papua", "Latitude": -6.3295533, "Longitude": 139.2877312},
    {"Wilayah": "Asmat", "Provinsi": "Papua", "Latitude": -5.5314486, "Longitude": 138.7896921},
    {"Wilayah": "Yahukimo", "Provinsi": "Papua", "Latitude": -4.3739458, "Longitude": 139.4648162},
    {"Wilayah": "Pegunungan Bintang", "Provinsi": "Papua", "Latitude": -4.475492, "Longitude": 140.5576777},
    {"Wilayah": "Tolikara", "Provinsi": "Papua", "Latitude": -3.4496601, "Longitude": 138.3491294},
    {"Wilayah": "Keerom", "Provinsi": "Papua", "Latitude": -3.3335922, "Longitude": 140.6726625},
    {"Wilayah": "Waropen", "Provinsi": "Papua", "Latitude": -2.7187965, "Longitude": 136.6504111},
    {"Wilayah": "Supiori", "Provinsi": "Papua", "Latitude": -0.7535972, "Longitude": 135.6349645},
    {"Wilayah": "Mamberamo Raya", "Provinsi": "Papua", "Latitude": -2.2827389, "Longitude": 138.02109},
    {"Wilayah": "Nduga", "Provinsi": "Papua", "Latitude": -4.4431202, "Longitude": 138.2248381},
    {"Wilayah": "Lanny Jaya", "Provinsi": "Papua", "Latitude": -3.9977349, "Longitude": 138.3731165},
    {"Wilayah": "Mamberamo Tengah", "Provinsi": "Papua", "Latitude": -3.5335458, "Longitude": 139.0177409},
    {"Wilayah": "Yalimo", "Provinsi": "Papua", "Latitude": -3.7353308, "Longitude": 139.5505815},
    {"Wilayah": "Puncak", "Provinsi": "Papua", "Latitude": -3.62565, "Longitude": 137.4892467},
    {"Wilayah": "Dogiyai", "Provinsi": "Papua", "Latitude": -4.004751, "Longitude": 135.7166964},
    {"Wilayah": "Intan Jaya", "Provinsi": "Papua", "Latitude": -3.5229883, "Longitude": 136.7184661},
    {"Wilayah": "Deiyai", "Provinsi": "Papua", "Latitude": -4.1879386, "Longitude": 136.4453126}
]

# Parameter yang valid untuk daily & RE
parameter_list = [
    "ALLSKY_SFC_SW_DWN",   # Radiasi matahari (target)
    "T2M", "T2M_MAX", "T2M_MIN",  # Suhu
    "RH2M",                # Kelembapan relatif
    "WS10M",               # Kecepatan angin 10m (terbaik untuk PLTA)
    "WD10M",               # Arah angin 10m
    "WS50M",               # Kecepatan angin 50m
    "PRECTOTCORR",         # Presipitasi
    "PS",                  # Tekanan permukaan
    "TS"                   # Suhu permukaan tanah
]

parameter_str = ",".join(parameter_list)

# Membuat folder utama data
base_folder = "NASA_Power_Data_2019-2025"
os.makedirs(base_folder, exist_ok=True)

# Konfigurasi retry untuk requests
def create_session_with_retry():
    session = requests.Session()
    retry_strategy = Retry(
        total=5,  # Total retry attempts
        backoff_factor=1,  # Time between retries: 1, 2, 4, 8, 16 seconds
        status_forcelist=[429, 500, 502, 503, 504],  # HTTP status codes to retry
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

# Dictionary untuk menyimpan hasil
downloaded_files = {}
failed_locations = []

# Loop ambil data
for lokasi in lokasi_list:
    nama_wilayah = lokasi["Wilayah"]
    provinsi = lokasi["Provinsi"]
    lat = lokasi["Latitude"]
    lon = lokasi["Longitude"]

    print(f"\n📡 Mengambil data untuk {nama_wilayah}, {provinsi}...")

    # Membuat folder provinsi jika belum ada
    provinsi_folder = os.path.join(base_folder, provinsi)
    os.makedirs(provinsi_folder, exist_ok=True)

    base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "start": "20190101",
        "end": "20250701",
        "latitude": lat,
        "longitude": lon,
        "community": "RE",
        "parameters": parameter_str,
        "format": "JSON"
    }

    # Retry logic untuk setiap lokasi
    max_retries = 3
    retry_count = 0
    success = False
    
    while retry_count < max_retries and not success:
        try:
            if retry_count > 0:
                print(f"🔄 Mencoba ulang ({retry_count}/{max_retries}) untuk {nama_wilayah}...")
                time.sleep(2 ** retry_count)  # Exponential backoff: 2, 4, 8 seconds
            
            session = create_session_with_retry()
            response = session.get(base_url, params=params, timeout=30)
            response.raise_for_status()
            data_json = response.json()

            # Menyiapkan data untuk disimpan
            processed_data = {
                "metadata": {
                    "wilayah": nama_wilayah,
                    "provinsi": provinsi,
                    "latitude": lat,
                    "longitude": lon,
                    "tanggal_download": pd.Timestamp.now().isoformat(),
                    "periode_data": "2019-01-01 to 2025-07-01"
                },
                "raw_data": data_json,
                "processed_data": {}
            }

            # Proses data parameter jika ada
            parameter_data = data_json.get('properties', {}).get('parameter', {})
            if parameter_data:
                df = pd.DataFrame(parameter_data)
                df.index = pd.to_datetime(df.index, format="%Y%m%d")

                # Rename kolom agar lebih mudah dibaca
                df = df.rename(columns={
                    'ALLSKY_SFC_SW_DWN': 'Radiasi',
                    'T2M': 'Suhu',
                    'T2M_MAX': 'SuhuMax',
                    'T2M_MIN': 'SuhuMin',
                    'RH2M': 'Kelembapan',
                    'WS10M': 'Angin10m',
                    'WD10M': 'ArahAngin10m',
                    'WS50M': 'Angin50m',
                    'PRECTOTCORR': 'Hujan',
                    'PS': 'Tekanan',
                    'TS': 'SuhuTanah'
                })

                # Konversi DataFrame ke format yang bisa disimpan ke JSON
                processed_data["processed_data"] = {
                    "dataframe_index": df.index.strftime('%Y-%m-%d').tolist(),
                    "dataframe_columns": df.columns.tolist(),
                    "dataframe_values": df.values.tolist(),
                    "summary_stats": df.describe().to_dict()
                }

                # Nama file JSON (mengganti spasi dengan underscore untuk keamanan file)
                file_name = f"{nama_wilayah.replace(' ', '_')}.json"
                file_path = os.path.join(provinsi_folder, file_name)

                # Simpan ke file JSON
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(processed_data, f, indent=2, ensure_ascii=False)

                downloaded_files[nama_wilayah] = file_path
                print(f"✅ Data berhasil disimpan: {file_path}")
                print(f"   📊 {len(df)} hari, {df.shape[1]} variabel")
                success = True
            else:
                print(f"⚠️ Data parameter kosong untuk {nama_wilayah}.")
                success = True  # Tidak perlu retry jika data kosong

        except requests.exceptions.RequestException as e:
            retry_count += 1
            if retry_count >= max_retries:
                print(f"❌ Gagal mengambil data dari {nama_wilayah} setelah {max_retries} percobaan: {e}")
                failed_locations.append({
                    "wilayah": nama_wilayah,
                    "provinsi": provinsi,
                    "error": str(e)
                })
            else:
                print(f"⚠️ Percobaan {retry_count} gagal untuk {nama_wilayah}: {e}")
                
        except Exception as e:
            retry_count += 1
            if retry_count >= max_retries:
                print(f"❌ Error saat menyimpan data {nama_wilayah} setelah {max_retries} percobaan: {e}")
                failed_locations.append({
                    "wilayah": nama_wilayah,
                    "provinsi": provinsi,
                    "error": str(e)
                })
            else:
                print(f"⚠️ Percobaan {retry_count} gagal untuk {nama_wilayah}: {e}")

# Menampilkan ringkasan hasil download
print(f"\n🎉 DOWNLOAD SELESAI!")
print(f"📁 Total file berhasil didownload: {len(downloaded_files)}")
print(f"📁 Total file gagal: {len(failed_locations)}")
print(f"📁 Lokasi folder utama: {os.path.abspath(base_folder)}")

# Menampilkan daftar lokasi yang gagal
if failed_locations:
    print(f"\n❌ Lokasi yang gagal didownload:")
    for failed in failed_locations:
        print(f"   • {failed['wilayah']}, {failed['provinsi']}: {failed['error']}")

# Menampilkan struktur folder yang dibuat
print(f"\n📂 Struktur folder:")
for root, dirs, files in os.walk(base_folder):
    level = root.replace(base_folder, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}{os.path.basename(root)}/')
    subindent = ' ' * 2 * (level + 1)
    for file in files:
        print(f'{subindent}{file}')

