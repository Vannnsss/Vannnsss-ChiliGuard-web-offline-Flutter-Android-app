import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:mobile_app/debug_logger.dart';
import 'package:mobile_app/disease_info.dart';

class Detection {
  final int classId;
  final String className;
  final double confidence;
  final double x1;
  final double y1;
  final double x2;
  final double y2;

  const Detection({
    required this.classId,
    required this.className,
    required this.confidence,
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
  });
}

class PredictionResult {
  final int imageWidth;
  final int imageHeight;
  final double inferenceMs;
  final List<Detection> detections;
  final Map<String, int> counts;

  const PredictionResult({
    required this.imageWidth,
    required this.imageHeight,
    required this.inferenceMs,
    required this.detections,
    required this.counts,
  });
}

class LetterboxData {
  final Float32List tensor;
  final double scale;
  final int padLeft;
  final int padTop;
  final int origWidth;
  final int origHeight;

  const LetterboxData({
    required this.tensor,
    required this.scale,
    required this.padLeft,
    required this.padTop,
    required this.origWidth,
    required this.origHeight,
  });
}

LetterboxData preprocessLetterbox(img.Image src, {int targetSize = 640}) {
  final origW = src.width;
  final origH = src.height;
  final scale = math.min(targetSize / origW, targetSize / origH);
  final newW = (origW * scale).round();
  final newH = (origH * scale).round();
  final padLeft = ((targetSize - newW) / 2).floor();
  final padTop = ((targetSize - newH) / 2).floor();

  final resized = img.copyResize(
    src,
    width: newW,
    height: newH,
    interpolation: img.Interpolation.linear,
  );

  final canvas = img.Image(width: targetSize, height: targetSize);
  img.fill(canvas, color: img.ColorRgb8(114, 114, 114));
  img.compositeImage(canvas, resized, dstX: padLeft, dstY: padTop);

  final planeSize = targetSize * targetSize;
  final tensor = Float32List(3 * planeSize);
  for (int y = 0; y < targetSize; y++) {
    for (int x = 0; x < targetSize; x++) {
      final p = canvas.getPixel(x, y);
      final idx = y * targetSize + x;
      tensor[idx] = p.r / 255.0;
      tensor[planeSize + idx] = p.g / 255.0;
      tensor[2 * planeSize + idx] = p.b / 255.0;
    }
  }

  return LetterboxData(
    tensor: tensor,
    scale: scale,
    padLeft: padLeft,
    padTop: padTop,
    origWidth: origW,
    origHeight: origH,
  );
}

List<Detection> postprocessYoloOutput({
  required List<double> rawOutput,
  required int numAnchors,
  required int numClasses,
  required double scale,
  required int padLeft,
  required int padTop,
  required int origWidth,
  required int origHeight,
  int targetSize = 640,
  double confThreshold = 0.25,
  double iouThreshold = 0.45,
}) {
  // Deteksi apakah koordinat ternormalisasi [0..1] (TFLite) atau piksel [0..640]
  bool normalized = true;
  for (int i = 0; i < numAnchors && i < 200; i++) {
    if (rawOutput[i] > 2.0 || rawOutput[numAnchors + i] > 2.0) {
      normalized = false;
      break;
    }
  }
  final coordMul = normalized ? targetSize.toDouble() : 1.0;

  final candidates = <Detection>[];

  for (int i = 0; i < numAnchors; i++) {
    int bestCls = 0;
    double bestScore = -1.0;

    for (int c = 0; c < numClasses; c++) {
      final score = rawOutput[(4 + c) * numAnchors + i];
      if (score > bestScore) {
        bestScore = score;
        bestCls = c;
      }
    }

    if (bestScore < confThreshold) continue;

    final cx = rawOutput[i] * coordMul;
    final cy = rawOutput[numAnchors + i] * coordMul;
    final w = rawOutput[2 * numAnchors + i] * coordMul;
    final h = rawOutput[3 * numAnchors + i] * coordMul;

    final x1 = ((cx - w / 2 - padLeft) / scale).clamp(0.0, origWidth.toDouble());
    final y1 = ((cy - h / 2 - padTop) / scale).clamp(0.0, origHeight.toDouble());
    final x2 = ((cx + w / 2 - padLeft) / scale).clamp(0.0, origWidth.toDouble());
    final y2 = ((cy + h / 2 - padTop) / scale).clamp(0.0, origHeight.toDouble());

    if (x2 <= x1 || y2 <= y1) continue;

    final clsName = bestCls < yoloClassNames.length
        ? yoloClassNames[bestCls]
        : 'Class $bestCls';

    candidates.add(Detection(
      classId: bestCls,
      className: clsName,
      confidence: bestScore,
      x1: x1,
      y1: y1,
      x2: x2,
      y2: y2,
    ));
  }

  candidates.sort((a, b) => b.confidence.compareTo(a.confidence));

  final kept = <Detection>[];
  for (final cand in candidates) {
    bool suppress = false;
    for (final existing in kept) {
      if (existing.classId == cand.classId &&
          _computeIoU(existing, cand) > iouThreshold) {
        suppress = true;
        break;
      }
    }
    if (!suppress) kept.add(cand);
  }

  return kept;
}

double _computeIoU(Detection a, Detection b) {
  final interX1 = math.max(a.x1, b.x1);
  final interY1 = math.max(a.y1, b.y1);
  final interX2 = math.min(a.x2, b.x2);
  final interY2 = math.min(a.y2, b.y2);

  final interW = math.max(0.0, interX2 - interX1);
  final interH = math.max(0.0, interY2 - interY1);
  final interArea = interW * interH;
  if (interArea <= 0) return 0.0;

  final areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  final areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  final unionArea = areaA + areaB - interArea;
  return unionArea > 0 ? interArea / unionArea : 0.0;
}

class YoloService {
  static const int inputSize = 640;
  static const int numAnchors = 8400;
  static const MethodChannel _channel = MethodChannel('com.chiliguard.app/yolo');

  bool _ready = false;
  bool get isReady => _ready;

  Future<void> init() async {
    if (_ready) return;
    DebugLogger.log('YoloService.init: memuat assets/models/best.tflite (TFLite)...');
    final info = await _channel.invokeMapMethod<String, dynamic>(
      'init',
      {'logPath': DebugLogger.logFilePath},
    );
    _ready = true;
    DebugLogger.log('YoloService.init: OK ($info)');
  }

  Future<PredictionResult> predictBytes(
    Uint8List imageBytes, {
    double confThreshold = 0.25,
    double iouThreshold = 0.45,
  }) async {
    if (!_ready) {
      throw StateError('Model belum dimuat.');
    }
    if (imageBytes.isEmpty) {
      throw ArgumentError('Data gambar kosong.');
    }

    DebugLogger.log('predictBytes: mulai (${imageBytes.length} bytes)');
    final sw = Stopwatch()..start();
    try {
      final resp = await _channel.invokeMapMethod<String, dynamic>('runBytes', {
        'bytes': imageBytes,
        'targetSize': inputSize,
      });
      sw.stop();

      if (resp == null) {
        throw StateError('Output inferensi kosong.');
      }

      final outList = resp['output'] as Float32List;
      final origWidth = resp['origWidth'] as int;
      final origHeight = resp['origHeight'] as int;
      final scale = (resp['scale'] as num).toDouble();
      final padLeft = resp['padLeft'] as int;
      final padTop = resp['padTop'] as int;

      DebugLogger.log(
        'predictBytes: TFLite OK (${outList.length} elemen, ${sw.elapsedMilliseconds} ms)',
      );

      final rawDoubles = outList.map((e) => e.toDouble()).toList();
      final detections = postprocessYoloOutput(
        rawOutput: rawDoubles,
        numAnchors: numAnchors,
        numClasses: yoloClassNames.length,
        scale: scale,
        padLeft: padLeft,
        padTop: padTop,
        origWidth: origWidth,
        origHeight: origHeight,
        confThreshold: confThreshold,
        iouThreshold: iouThreshold,
      );
      DebugLogger.log('predictBytes: postprocess OK (${detections.length} deteksi)');

      final counts = <String, int>{};
      for (final d in detections) {
        counts[d.className] = (counts[d.className] ?? 0) + 1;
      }

      return PredictionResult(
        imageWidth: origWidth,
        imageHeight: origHeight,
        inferenceMs: sw.elapsedMicroseconds / 1000.0,
        detections: detections,
        counts: counts,
      );
    } catch (e, st) {
      DebugLogger.log('predictBytes ERROR: $e\n$st');
      rethrow;
    }
  }

  Future<void> dispose() async {
    if (!_ready) return;
    _ready = false;
    try {
      await _channel.invokeMethod<void>('dispose');
    } catch (_) {}
  }
}
