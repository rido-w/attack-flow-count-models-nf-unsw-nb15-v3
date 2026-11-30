"""
jalankan_semua.py -- menjalankan ulang semua notebook reproduksi naskah dalam satu perintah.

Cara pakai (dari folder ini, di Anaconda Prompt / terminal):
    python jalankan_semua.py              # cek lingkungan, lalu jalankan notebook 01-09 dan 11 berurutan
    python jalankan_semua.py 02 04        # hanya notebook 02 dan 04
    python jalankan_semua.py --cek        # hanya cek lingkungan & data, tanpa menjalankan
    python jalankan_semua.py --tanpa 05   # semua kecuali notebook 05 (simulasi)

Notebook 00 (ekstraksi dari file mentah, opsional) dan 10 (R, kernel "ir") tidak dijalankan skrip ini.

Setiap notebook dijalankan dari awal di kernel baru, lalu disimpan dengan output terbaru di file yang sama.
Bila sebuah notebook gagal, versi dengan pesan galatnya disimpan sebagai <nama>.GAGAL.ipynb, file aslinya
tidak ditimpa, dan notebook berikutnya tetap dijalankan. Ringkasan ditulis ke hasil/LOG_jalan_semua.csv.

Tutup tab notebook di Jupyter/VS Code sebelum menjalankan skrip ini, supaya hasil baru tidak tertimpa
versi lama yang masih terbuka.
"""
import argparse
import re
import importlib
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

DIR_INI = Path(__file__).resolve().parent
DIR_HASIL = DIR_INI / "hasil"

# Versi paket saat hasil arsip dibuat (November 2026). Versi lain biasanya tetap jalan,
# tetapi angka optimisasi model zero-inflated bisa berbeda sedikit.
VERSI_ACUAN = {"numpy": "2.5.3", "pandas": "3.0.5", "scipy": "1.18.1", "statsmodels": "0.15.0", "matplotlib": "3.11.2"}

# Perkiraan waktu jalan di lingkungan uji (menit); di laptop bisa 2-3 kali lebih lama.
PERKIRAAN_MENIT = {"01": 1, "02": 10, "03": 5, "04": 6, "05": 4, "06": 1, "07": 3, "08": 4, "09": 3, "11": 1}


def cek_lingkungan():
    print("=" * 70)
    print(f"Python {platform.python_version()} | {platform.platform()}")
    ok = True
    for paket, acuan in VERSI_ACUAN.items():
        try:
            v = importlib.import_module(paket).__version__
            tanda = "" if v == acuan else f"   (acuan arsip: {acuan})"
            print(f"  {paket:12s} {v}{tanda}")
        except ImportError:
            print(f"  {paket:12s} TIDAK TERPASANG  -> pip install {paket}")
            ok = False
    for paket in ["nbformat", "nbclient", "ipykernel"]:
        try:
            importlib.import_module(paket)
        except ImportError:
            print(f"  {paket:12s} TIDAK TERPASANG  -> pip install {paket}")
            ok = False

    print("\nData dan folder:")
    v20 = DIR_INI / "data" / "V20_fitur_per_menit_per_label.csv"
    cache = DIR_INI / "data" / "cache_data_asli"
    for nama, p, wajib in [
        ("pustaka_count.py dan pustaka_revisi.py", DIR_INI / "pustaka_revisi.py", True),
        ("Data per menit V20", v20, True),
        ("Agregasi data asli R04 (NetFlow per subnet/label)", cache / "R04_netflow_per_menit_subnet_label.csv", True),
        ("Agregasi data asli R05 (UNSW-NB15 per menit)", cache / "R05_unsw_asli_per_menit.csv", True),
        ("Ground truth ringkas R05c", cache / "R05c_ground_truth_ringkas.csv.gz", True),
        ("File mentah NetFlow-v3 (opsional)", DIR_INI.parent / "Data_Set" / "NF-UNSW-NB15-v3" / "data" / "NF-UNSW-NB15-v3.csv", False),
        ("UNSW-NB15 asli (opsional)", DIR_INI.parent / "Data_Set" / "UNSW-NB15-asli" / "UNSW-NB15_1.csv", False),
    ]:
        ada = p.exists()
        print(f"  [{'ada' if ada else ('HILANG' if wajib else 'tidak ada')}] {nama}")
        ok = ok and (ada or not wajib)
    print("=" * 70)
    return ok


def jalankan(path, timeout_detik):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(path, as_version=4)
    kernel = nb.metadata.get("kernelspec", {}).get("name", "python3")
    klien = NotebookClient(nb, timeout=timeout_detik, kernel_name=kernel,
                           resources={"metadata": {"path": str(path.parent)}})
    t0 = time.time()
    try:
        klien.execute()
        nbformat.write(nb, path)
        gagal = path.with_name(path.stem + ".GAGAL.ipynb")
        if gagal.exists():
            gagal.unlink()
        return "berhasil", time.time() - t0, ""
    except Exception as e:                                   # simpan versi gagal terpisah, jangan timpa arsip
        nbformat.write(nb, path.with_name(path.stem + ".GAGAL.ipynb"))
        pesan = re.sub(r"\x1b\[[0-9;]*m", "", str(e)).strip().splitlines()   # buang kode warna terminal
        return "GAGAL", time.time() - t0, (pesan[-1] if pesan else repr(e))[:300]


def main():
    ap = argparse.ArgumentParser(description="Jalankan ulang notebook reproduksi naskah.")
    ap.add_argument("nomor", nargs="*", help="nomor notebook, mis. 01 03 (default: semua)")
    ap.add_argument("--tanpa", nargs="*", default=[], help="nomor notebook yang dilewati")
    ap.add_argument("--cek", action="store_true", help="hanya cek lingkungan dan data")
    ap.add_argument("--timeout", type=int, default=7200, help="batas waktu per sel (detik), default 7200")
    a = ap.parse_args()

    ok = cek_lingkungan()
    if a.cek:
        return
    if not ok:
        print("Ada paket atau data wajib yang hilang. Perbaiki dulu, lalu jalankan lagi.")
        sys.exit(1)

    daftar = []
    semua = sorted(p for p in DIR_INI.glob("[01][0-9]_*.ipynb") if ".GAGAL" not in p.name and not p.name.startswith(("00_", "10_")))   # 00 opsional, 10 = notebook R
    pilih = [p for p in semua if (not a.nomor or p.name[:2] in a.nomor) and p.name[:2] not in a.tanpa]
    daftar += pilih
    if not daftar:
        print("Tidak ada notebook yang cocok."); return
    est = sum(PERKIRAAN_MENIT.get(p.name[:2], 3) for p in pilih)
    print(f"Akan menjalankan {len(daftar)} notebook (perkiraan ±{est} menit di lingkungan uji):")
    for p in daftar:
        print("  -", p.parent.name[:3], p.name)

    import pandas as pd
    log = []
    for p in daftar:
        print(f"\n[{datetime.now():%H:%M:%S}] {p.name} ...", flush=True)
        status, durasi, pesan = jalankan(p, a.timeout)
        print(f"    {status} ({durasi / 60:.1f} menit){'  -> ' + pesan if pesan else ''}")
        log.append(dict(waktu=datetime.now().isoformat(timespec="seconds"), folder=p.parent.name, notebook=p.name,
                        status=status, durasi_menit=round(durasi / 60, 2), pesan=pesan,
                        python=platform.python_version(),
                        **{k: importlib.import_module(k).__version__ for k in VERSI_ACUAN}))
    DIR_HASIL.mkdir(exist_ok=True)
    f = DIR_HASIL / "LOG_jalan_semua.csv"
    df = pd.DataFrame(log)
    if f.exists():
        df = pd.concat([pd.read_csv(f), df], ignore_index=True)
    df.to_csv(f, index=False)
    n_gagal = sum(r["status"] != "berhasil" for r in log)
    print(f"\nSelesai: {len(log) - n_gagal} berhasil, {n_gagal} gagal. Log: {f}")
    if n_gagal:
        print("Buka file *.GAGAL.ipynb untuk melihat sel yang error.")


if __name__ == "__main__":
    main()
