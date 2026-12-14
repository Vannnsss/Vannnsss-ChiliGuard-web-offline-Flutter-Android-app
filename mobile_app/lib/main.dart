import 'dart:async';
import 'dart:math' as math;
import 'dart:ui';

import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';
import 'package:mobile_app/debug_logger.dart';
import 'package:mobile_app/disease_info.dart';
import 'package:mobile_app/yolo_service.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  DebugLogger.initAndLoadPrevious();
  FlutterError.onError = (details) {
    DebugLogger.log('FlutterError: ${details.exceptionAsString()}\n${details.stack}');
    FlutterError.presentError(details);
  };
  PlatformDispatcher.instance.onError = (error, stack) {
    DebugLogger.log('UncaughtError: $error\n$stack');
    return false;
  };
  runZonedGuarded(
    () => runApp(const ChiliGuardApp()),
    (error, stack) => DebugLogger.log('ZoneError: $error\n$stack'),
  );
}

class ChiliGuardApp extends StatelessWidget {
  final YoloService? yoloService;

  const ChiliGuardApp({super.key, this.yoloService});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ChiliGuard Offline',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: const Color(0xFF059669),
        useMaterial3: true,
      ),
      home: HomePage(yoloService: yoloService),
    );
  }
}

class HomePage extends StatefulWidget {
  final YoloService? yoloService;

  const HomePage({super.key, this.yoloService});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  late final YoloService _yolo;
  final ImagePicker _picker = ImagePicker();

  bool _modelLoading = true;
  bool _predicting = false;
  String? _errorMsg;

  double _confThreshold = 0.25;
  double _iouThreshold = 0.45;

  Uint8List? _imageBytes;
  PredictionResult? _result;

  @override
  void initState() {
    super.initState();
    _yolo = widget.yoloService ?? YoloService();
    _initModel();
  }

  Future<void> _initModel() async {
    try {
      await _yolo.init();
      if (mounted) {
        setState(() => _modelLoading = false);
        await _checkLostImage();
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _modelLoading = false;
          _errorMsg = 'Gagal memuat model offline: $e';
        });
      }
    }
  }

  Future<void> _checkLostImage() async {
    try {
      final response = await _picker.retrieveLostData();
      if (response.isEmpty || response.file == null) return;
      final bytes = await response.file!.readAsBytes();
      await _runDetection(bytes);
    } catch (_) {
      // Abaikan jika tidak didukung di platform non-Android (mis. test)
    }
  }

  @override
  void dispose() {
    if (widget.yoloService == null) {
      _yolo.dispose();
    }
    super.dispose();
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      DebugLogger.log('pickImage: source=$source');
      final picked = await _picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 85,
      );
      if (picked == null) {
        DebugLogger.log('pickImage: dibatalkan user');
        return;
      }
      DebugLogger.log('pickImage: path=${picked.path}');
      final bytes = await picked.readAsBytes();
      await _runDetection(bytes);
    } catch (e, st) {
      DebugLogger.log('pickImage ERROR: $e\n$st');
      if (mounted) {
        setState(() => _errorMsg = 'Gagal mengambil gambar: $e');
      }
    }
  }

  void _showDebugLog() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (ctx) => DraggableScrollableSheet(
        initialChildSize: 0.7,
        maxChildSize: 0.95,
        expand: false,
        builder: (_, scrollCtrl) => Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text(
                    'Debug & Crash Log',
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                  ),
                  Row(
                    children: [
                      TextButton.icon(
                        onPressed: () {
                          Clipboard.setData(
                              ClipboardData(text: DebugLogger.dumpAll()));
                          ScaffoldMessenger.of(ctx).showSnackBar(
                            const SnackBar(content: Text('Log disalin')),
                          );
                        },
                        icon: const Icon(Icons.copy, size: 16),
                        label: const Text('Salin'),
                      ),
                      TextButton(
                        onPressed: () {
                          DebugLogger.clear();
                          Navigator.pop(ctx);
                        },
                        child: const Text('Hapus'),
                      ),
                    ],
                  ),
                ],
              ),
              const Divider(),
              Expanded(
                child: SingleChildScrollView(
                  controller: scrollCtrl,
                  child: SelectableText(
                    DebugLogger.dumpAll(),
                    style: const TextStyle(fontFamily: 'monospace', fontSize: 11),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Future<void> _loadSample(SampleAsset sample) async {
    try {
      final data = await rootBundle.load(sample.assetPath);
      final bytes =
          data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
      await _runDetection(bytes);
    } catch (e) {
      setState(() => _errorMsg = 'Gagal memuat sampel: $e');
    }
  }

  Future<void> _runDetection(Uint8List bytes) async {
    if (_modelLoading || !_yolo.isReady) return;
    setState(() {
      _imageBytes = bytes;
      _predicting = true;
      _errorMsg = null;
    });
    try {
      final res = await _yolo.predictBytes(
        bytes,
        confThreshold: _confThreshold,
        iouThreshold: _iouThreshold,
      );
      if (mounted) {
        setState(() {
          _result = res;
          _predicting = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _predicting = false;
          _errorMsg = 'Deteksi gagal: $e';
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(
        title: const Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'ChiliGuard AI (Offline)',
              style: TextStyle(fontWeight: FontWeight.bold, fontSize: 18),
            ),
            Text(
              'YOLOv8n • Deteksi Penyakit & Hama Cabai',
              style: TextStyle(fontSize: 12),
            ),
          ],
        ),
        actions: [
          IconButton(
            tooltip: 'Debug & Crash Log',
            icon: const Icon(Icons.bug_report_outlined),
            onPressed: _showDebugLog,
          ),
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: Chip(
              avatar: Icon(
                _modelLoading
                    ? Icons.hourglass_top
                    : (_yolo.isReady ? Icons.check_circle : Icons.error),
                size: 16,
                color: _yolo.isReady ? Colors.green : Colors.orange,
              ),
              label: Text(
                _modelLoading ? 'Memuat' : (_yolo.isReady ? 'Siap' : 'Error'),
                style: const TextStyle(fontSize: 12),
              ),
            ),
          ),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: [
            if (_errorMsg != null)
              Container(
                margin: const EdgeInsets.only(bottom: 12),
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: cs.errorContainer,
                  borderRadius: BorderRadius.circular(10),
                ),
                child: Text(
                  _errorMsg!,
                  style: TextStyle(color: cs.onErrorContainer, fontSize: 13),
                ),
              ),

            // Tombol Kamera & Galeri
            Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: (_modelLoading || _predicting)
                        ? null
                        : () => _pickImage(ImageSource.camera),
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('Kamera'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: (_modelLoading || _predicting)
                        ? null
                        : () => _pickImage(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Galeri'),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),

            // Sampel Bawaan
            const Text(
              'Atau uji dengan sampel bawaan:',
              style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 6),
            SizedBox(
              height: 38,
              child: ListView.separated(
                scrollDirection: Axis.horizontal,
                itemCount: sampleAssets.length,
                separatorBuilder: (_, _) => const SizedBox(width: 8),
                itemBuilder: (_, idx) {
                  final s = sampleAssets[idx];
                  return ActionChip(
                    label: Text(s.label, style: const TextStyle(fontSize: 12)),
                    onPressed: (_modelLoading || _predicting)
                        ? null
                        : () => _loadSample(s),
                  );
                },
              ),
            ),
            const SizedBox(height: 12),

            // Slider Threshold
            Card(
              elevation: 0,
              shape: RoundedRectangleBorder(
                side: BorderSide(color: cs.outlineVariant),
                borderRadius: BorderRadius.circular(12),
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                child: Column(
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        const Text('Confidence Threshold',
                            style: TextStyle(fontSize: 12)),
                        Text(_confThreshold.toStringAsFixed(2),
                            style: const TextStyle(
                                fontSize: 12, fontWeight: FontWeight.bold)),
                      ],
                    ),
                    Slider(
                      value: _confThreshold,
                      min: 0.05,
                      max: 0.95,
                      divisions: 18,
                      onChanged: (v) => setState(() => _confThreshold = v),
                      onChangeEnd: (_) {
                        if (_imageBytes != null) _runDetection(_imageBytes!);
                      },
                    ),
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        const Text('IoU Threshold',
                            style: TextStyle(fontSize: 12)),
                        Text(_iouThreshold.toStringAsFixed(2),
                            style: const TextStyle(
                                fontSize: 12, fontWeight: FontWeight.bold)),
                      ],
                    ),
                    Slider(
                      value: _iouThreshold,
                      min: 0.05,
                      max: 0.95,
                      divisions: 18,
                      onChanged: (v) => setState(() => _iouThreshold = v),
                      onChangeEnd: (_) {
                        if (_imageBytes != null) _runDetection(_imageBytes!);
                      },
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 14),

            // Preview Gambar & Bounding Box
            Container(
              height: 300,
              decoration: BoxDecoration(
                color: Colors.grey.shade100,
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: cs.outlineVariant),
              ),
              clipBehavior: Clip.antiAlias,
              child: _imageBytes == null
                  ? const Center(
                      child: Text(
                        'Ambil foto daun cabai atau pilih sampel di atas.',
                        style: TextStyle(color: Colors.grey, fontSize: 13),
                      ),
                    )
                  : Stack(
                      fit: StackFit.expand,
                      children: [
                        LayoutBuilder(
                          builder: (context, constraints) {
                            return Stack(
                              fit: StackFit.expand,
                              children: [
                                Image.memory(
                                  _imageBytes!,
                                  fit: BoxFit.contain,
                                ),
                                if (_result != null)
                                  CustomPaint(
                                    painter: _BoxPainter(
                                      result: _result!,
                                      boxSize: Size(
                                        constraints.maxWidth,
                                        constraints.maxHeight,
                                      ),
                                    ),
                                  ),
                              ],
                            );
                          },
                        ),
                        if (_predicting)
                          Container(
                            color: Colors.black38,
                            child: const Center(
                              child: CircularProgressIndicator(
                                  color: Colors.white),
                            ),
                          ),
                      ],
                    ),
            ),

            if (_result != null) ...[
              const SizedBox(height: 12),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(
                    'Terdeteksi: ${_result!.detections.length} objek',
                    style: const TextStyle(fontWeight: FontWeight.bold),
                  ),
                  Text(
                    'Inferensi: ${_result!.inferenceMs.toStringAsFixed(1)} ms',
                    style: TextStyle(fontSize: 12, color: cs.onSurfaceVariant),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              const Text(
                'Rekomendasi Penanganan',
                style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 8),
              if (_result!.counts.isEmpty)
                const Text(
                  'Tidak ada objek terdeteksi pada threshold saat ini. Coba turunkan Confidence Threshold.',
                  style: TextStyle(fontSize: 13, color: Colors.grey),
                )
              else
                ..._result!.counts.entries.map((entry) {
                  final info = diseaseInfoMap[entry.key];
                  final color = info?.color ?? Colors.blueGrey;
                  return Card(
                    margin: const EdgeInsets.only(bottom: 10),
                    elevation: 0,
                    shape: RoundedRectangleBorder(
                      side: BorderSide(color: color.withValues(alpha: 0.4)),
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: Padding(
                      padding: const EdgeInsets.all(12),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            children: [
                              Expanded(
                                child: Text(
                                  '${info?.namaId ?? entry.key} (${entry.key})',
                                  style: const TextStyle(
                                    fontWeight: FontWeight.bold,
                                    fontSize: 14,
                                  ),
                                ),
                              ),
                              Container(
                                padding: const EdgeInsets.symmetric(
                                    horizontal: 8, vertical: 3),
                                decoration: BoxDecoration(
                                  color: color.withValues(alpha: 0.15),
                                  borderRadius: BorderRadius.circular(12),
                                ),
                                child: Text(
                                  '${info?.status ?? "INFO"} • ${entry.value}x',
                                  style: TextStyle(
                                    color: color,
                                    fontSize: 11,
                                    fontWeight: FontWeight.bold,
                                  ),
                                ),
                              ),
                            ],
                          ),
                          if (info != null) ...[
                            const SizedBox(height: 6),
                            Text(info.deskripsi,
                                style: const TextStyle(fontSize: 12)),
                            const SizedBox(height: 6),
                            Text(
                              'Penanganan: ${info.penanganan}',
                              style: const TextStyle(
                                  fontSize: 12, fontWeight: FontWeight.w500),
                            ),
                          ],
                        ],
                      ),
                    ),
                  );
                }),
            ],
          ],
        ),
      ),
    );
  }
}

class _BoxPainter extends CustomPainter {
  final PredictionResult result;
  final Size boxSize;

  _BoxPainter({required this.result, required this.boxSize});

  @override
  void paint(Canvas canvas, Size size) {
    if (result.imageWidth <= 0 || result.imageHeight <= 0) return;

    final scale = math.min(
      boxSize.width / result.imageWidth,
      boxSize.height / result.imageHeight,
    );
    final renderW = result.imageWidth * scale;
    final renderH = result.imageHeight * scale;
    final offsetX = (boxSize.width - renderW) / 2;
    final offsetY = (boxSize.height - renderH) / 2;

    for (final d in result.detections) {
      final color = diseaseInfoMap[d.className]?.color ?? Colors.greenAccent;
      final paint = Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.5;

      final rect = Rect.fromLTRB(
        offsetX + d.x1 * scale,
        offsetY + d.y1 * scale,
        offsetX + d.x2 * scale,
        offsetY + d.y2 * scale,
      );
      canvas.drawRect(rect, paint);

      final label = '${d.className} ${(d.confidence * 100).toStringAsFixed(0)}%';
      final tp = TextPainter(
        text: TextSpan(
          text: ' $label ',
          style: const TextStyle(
            color: Colors.white,
            fontSize: 11,
            fontWeight: FontWeight.bold,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();

      final labelTop = math.max(0.0, rect.top - tp.height - 2);
      canvas.drawRect(
        Rect.fromLTWH(rect.left, labelTop, tp.width, tp.height + 2),
        Paint()..color = color,
      );
      tp.paint(canvas, Offset(rect.left, labelTop + 1));
    }
  }

  @override
  bool shouldRepaint(covariant _BoxPainter oldDelegate) {
    return oldDelegate.result != result || oldDelegate.boxSize != boxSize;
  }
}
