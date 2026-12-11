"""Operator utterances grouped by intent and by evaluation split."""

UTTERANCES = {
    "status": (
        ("cek status", "status mesin sekarang", "kondisi stasiun", "lihat status", "mesin lagi apa", "stasiun aktif ga", "status jalur", "apa statusnya"),
        ("stasiunnya lagi jalan?", "kasih status mesin"),
        ("mesin masih aktif?", "lihat keadaan jalur", "status alat saat ini"),
    ),
    "explain": (
        ("kenapa ditolak", "alasan tray gagal", "jelaskan hasil terakhir", "apa penyebab gagal", "kenapa masuk reject", "alasan keputusan", "kenapa perlu diperiksa", "lihat alasan hasil"),
        ("jelasin kenapa gagal", "apa alasan tray ditahan"),
        ("kenapa baki tadi ditolak", "jelaskan keputusan barusan", "apa yang bikin gagal"),
    ),
    "pause": (
        ("jeda mesin", "berhenti dulu", "pause stasiun", "tahan jalurnya", "stop sementara", "hentikan inspeksi dulu", "pause pemeriksaan", "jeda sebentar"),
        ("jeda prosesnya", "stop dulu ya"),
        ("tolong jeda inspeksi", "berhenti bentar", "pause jalur dulu"),
    ),
    "resume": (
        ("lanjutkan mesin", "jalan lagi", "resume stasiun", "lanjutkan pemeriksaan", "teruskan jalur", "mulai lagi", "aktifkan lagi", "lanjutin proses"),
        ("lanjut dari jeda", "teruskan inspeksi"),
        ("lanjutkan prosesnya", "resume jalurnya", "mesinnya jalan lagi"),
    ),
    "retry": (
        ("ambil foto ulang", "ulangi pengambilan gambar", "coba lagi fotonya", "ulang inspeksi", "foto ulang tray", "ambil ulang gambar", "periksa ulang", "ulangi foto terakhir"),
        ("cek ulang baki ini", "ambil fotonya sekali lagi"),
        ("ulang foto baki", "tolong ulangi pemeriksaan", "ambil gambar ulang"),
    ),
}

UNKNOWN = (
    ("ubah kata sandi", "mesin kopi dimana", "lanjut atau jeda", "berapa suhu ruangan"),
    ("pesan makan siang", "hapus semua log", "jeda atau lanjutkan?", "berapa harga mesinnya", "jangan jeda dulu"),
)

CONFLICTS = ("jeda", "pause", "stop", "berhenti", "hentikan", "tahan")
CONTINUE = ("lanjut", "resume", "teruskan", "mulai", "aktifkan")


def ambiguous(text):
    words = text.casefold().split()
    if any(word.strip(".,!?") in {"jangan", "tidak", "bukan", "atau"} for word in words):
        return True
    return any(word.startswith(CONFLICTS) for word in words) and any(
        word.startswith(CONTINUE) for word in words
    )
