import 'package:material_ui/material_ui.dart';

class DiseaseDetail {
  final String className;
  final String namaId;
  final String status;
  final Color color;
  final String deskripsi;
  final String penanganan;

  const DiseaseDetail({
    required this.className,
    required this.namaId,
    required this.status,
    required this.color,
    required this.deskripsi,
    required this.penanganan,
  });
}

const List<String> yoloClassNames = [
  'Anthracnose',
  'Aphid',
  'Armyworm',
  'Healthy',
  'Leaf spot',
  'Whitefly',
  'Yellowish',
];

const Map<String, DiseaseDetail> diseaseInfoMap = {
  'Anthracnose': DiseaseDetail(
    className: 'Anthracnose',
    namaId: 'Antraknosa (Patek)',
    status: 'TINGGI',
    color: Color(0xFFDC2626),
    deskripsi:
        'Infeksi jamur Colletotrichum yang menimbulkan bercak cekung kehitaman atau busuk pada buah dan daun cabai.',
    penanganan:
        'Petik dan musnahkan bagian tanaman terinfeksi, kurangi kelembapan berlebih, perbaiki drainase, serta aplikasikan fungisida berbahan aktif mankozeb, azoksistrobin, atau tembaga sesuai dosis anjuran.',
  ),
  'Aphid': DiseaseDetail(
    className: 'Aphid',
    namaId: 'Kutu Daun (Aphids)',
    status: 'WASPADA',
    color: Color(0xFFD97706),
    deskripsi:
        'Hama pengisap cairan tanaman yang bergerombol di pucuk atau balik daun, menyebabkan daun keriting dan menularkan virus.',
    penanganan:
        'Semprotkan insektisida nabati (minyak nimba/sabun kalium), manfaatkan predator alami (kumbang koksi), atau gunakan insektisida selektif bila populasi melewati ambang kendali.',
  ),
  'Armyworm': DiseaseDetail(
    className: 'Armyworm',
    namaId: 'Ulat Grayak',
    status: 'TINGGI',
    color: Color(0xFFEA580C),
    deskripsi:
        'Larva pemakan daun dan buah yang membuat lubang tidak beraturan dan dapat menggunduli daun dengan cepat.',
    penanganan:
        'Kumpulkan ulat dan kelompok telur secara manual pada pagi/sore hari, pasang perangkap feromon, atau aplikasikan biopestisida (Bacillus thuringiensis) / insektisida yang direkomendasikan.',
  ),
  'Healthy': DiseaseDetail(
    className: 'Healthy',
    namaId: 'Daun / Tanaman Sehat',
    status: 'SEHAT',
    color: Color(0xFF16A34A),
    deskripsi:
        'Tidak ditemukan gejala penyakit atau serangan hama yang signifikan pada area terdeteksi.',
    penanganan:
        'Pertahankan pemupukan berimbang, penyiraman teratur, sanitasi gulma, dan lakukan pemantauan rutin setiap 3-5 hari.',
  ),
  'Leaf spot': DiseaseDetail(
    className: 'Leaf spot',
    namaId: 'Bercak Daun (Leaf Spot)',
    status: 'WASPADA',
    color: Color(0xFFCA8A04),
    deskripsi:
        'Penyakit jamur/bakteri (umumnya Cercospora) yang ditandai bercak bulat kecokelatan atau kelabu dengan tepi gelap pada daun.',
    penanganan:
        'Buang daun yang terinfeksi berat, hindari penyiraman dari atas tajuk pada sore hari, dan gunakan fungisida protektif/sistemik sesuai anjuran.',
  ),
  'Whitefly': DiseaseDetail(
    className: 'Whitefly',
    namaId: 'Kutu Kebul (Whitefly)',
    status: 'TINGGI',
    color: Color(0xFF9333EA),
    deskripsi:
        'Serangga kecil berwarna putih di balik daun yang mengisap cairan daun dan menularkan virus kuning (Begomovirus).',
    penanganan:
        'Pasang perangkap likat kuning (yellow sticky trap), bersihkan gulma inang, gunakan mulsa plastik perak, dan kendalikan dengan minyak nimba atau insektisida terarah.',
  ),
  'Yellowish': DiseaseDetail(
    className: 'Yellowish',
    namaId: 'Daun Menguning (Yellowish)',
    status: 'TINGGI',
    color: Color(0xFFEAB308),
    deskripsi:
        'Gejala klorosis atau daun menguning yang sering berkaitan dengan infeksi virus kuning bawaan kutu kebul atau defisiensi nutrisi.',
    penanganan:
        'Cabut tanaman yang terserang parah agar tidak menular, kendalikan vektor kutu kebul di lahan, dan pastikan kecukupan unsur hara (N, Mg, Fe).',
  ),
};

class SampleAsset {
  final String label;
  final String assetPath;

  const SampleAsset({required this.label, required this.assetPath});
}

const List<SampleAsset> sampleAssets = [
  SampleAsset(
    label: 'Cabai Sehat',
    assetPath:
        'assets/samples/Cabai-sehat031_jpg.rf.c2b0e77e0b97683299cafe7c22aeca14.jpg',
  ),
  SampleAsset(
    label: 'Kutu Daun',
    assetPath:
        'assets/samples/Kutu-Daun-Persik-17-_jpg.rf.623823f741d405ea2e6c038cfced7c66.jpg',
  ),
  SampleAsset(
    label: 'Bercak Daun',
    assetPath:
        'assets/samples/leaf-spot38_jpg.rf.ad3ea85accf5743f9876c0790534c4e7.jpg',
  ),
  SampleAsset(
    label: 'Ulat Grayak',
    assetPath:
        'assets/samples/Ulat-Grayak-34-_jpg.rf.8cf52df3d95d236e9aa86921d2f5a5f9.jpg',
  ),
  SampleAsset(
    label: 'Daun Kuning',
    assetPath:
        'assets/samples/yellowish23-1-_jpg.rf.9edce26b415bbf2b0e68b38dbd919262.jpg',
  ),
  SampleAsset(
    label: 'Sampel Lain',
    assetPath:
        'assets/samples/images-2021-05-19T012708-278_jpg.rf.24a28610d624c4de2f42ff9e8eeed35a.jpg',
  ),
];
