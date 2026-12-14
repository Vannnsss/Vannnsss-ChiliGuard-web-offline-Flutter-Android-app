package com.chiliguard.app.mobile_app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import io.flutter.FlutterInjector
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.concurrent.Executors
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.roundToInt

class MainActivity : FlutterActivity() {
    private val channelName = "com.chiliguard.app/yolo"
    private val executor = Executors.newSingleThreadExecutor()

    @Volatile
    private var interpreter: Interpreter? = null

    @Volatile
    private var logFilePath: String? = null

    private fun logNative(msg: String) {
        try {
            val target = logFilePath?.let { File(it) } ?: File(cacheDir, "chiliguard_debug.log")
            target.appendText("[NATIVE] $msg\n")
        } catch (_: Throwable) {
        }
    }

    private fun loadModelMapped(assetName: String): MappedByteBuffer {
        val assetKey = FlutterInjector.instance().flutterLoader().getLookupKeyForAsset(assetName)
        val fd = assets.openFd(assetKey)
        FileInputStream(fd.fileDescriptor).use { fis ->
            val channel = fis.channel
            return channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, channelName)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "init" -> {
                        logFilePath = call.argument<String>("logPath")
                        executor.execute {
                            try {
                                logNative("init: memuat TFLite best.tflite...")
                                if (interpreter == null) {
                                    val mapped = loadModelMapped("assets/models/best.tflite")
                                    val opts = Interpreter.Options().apply {
                                        setNumThreads(2)
                                    }
                                    interpreter = Interpreter(mapped, opts)
                                }
                                val interp = interpreter!!
                                val inShape = interp.getInputTensor(0).shape().toList()
                                val outShape = interp.getOutputTensor(0).shape().toList()
                                logNative("init: OK in=$inShape out=$outShape")
                                runOnUiThread {
                                    result.success(mapOf("input" to inShape, "output" to outShape))
                                }
                            } catch (e: Throwable) {
                                logNative("INIT_ERROR: ${e.message}")
                                runOnUiThread {
                                    result.error("INIT_ERROR", e.message, e.stackTraceToString())
                                }
                            }
                        }
                    }

                    "runBytes" -> {
                        val imageBytes = call.argument<ByteArray>("bytes")
                        val targetSize = call.argument<Int>("targetSize") ?: 640
                        if (imageBytes == null || imageBytes.isEmpty()) {
                            result.error("INVALID_ARG", "Empty image bytes", null)
                            return@setMethodCallHandler
                        }
                        executor.execute {
                            var srcBmp: Bitmap? = null
                            var scaledBmp: Bitmap? = null
                            var canvasBmp: Bitmap? = null
                            try {
                                val interp = interpreter
                                    ?: throw IllegalStateException("TFLite interpreter not initialized")

                                logNative("K1: decodeBitmap (${imageBytes.size} bytes)")
                                srcBmp = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
                                    ?: throw IllegalArgumentException("Gagal decode gambar")

                                val origW = srcBmp.width
                                val origH = srcBmp.height
                                val scale = min(
                                    targetSize.toDouble() / origW,
                                    targetSize.toDouble() / origH
                                )
                                val newW = (origW * scale).roundToInt()
                                val newH = (origH * scale).roundToInt()
                                val padLeft = floor((targetSize - newW) / 2.0).toInt()
                                val padTop = floor((targetSize - newH) / 2.0).toInt()

                                logNative("K2: letterbox ${origW}x${origH} -> ${newW}x${newH}")
                                scaledBmp = Bitmap.createScaledBitmap(srcBmp, newW, newH, true)
                                canvasBmp = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
                                val canvas = Canvas(canvasBmp)
                                canvas.drawColor(Color.rgb(114, 114, 114))
                                canvas.drawBitmap(scaledBmp, padLeft.toFloat(), padTop.toFloat(), null)

                                val planeSize = targetSize * targetSize
                                val pixels = IntArray(planeSize)
                                canvasBmp.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)

                                // TFLite NHWC [1, 640, 640, 3] float32 [0..1]
                                val inputBuf = ByteBuffer
                                    .allocateDirect(planeSize * 3 * 4)
                                    .order(ByteOrder.nativeOrder())
                                for (px in pixels) {
                                    inputBuf.putFloat(((px shr 16) and 0xFF) / 255.0f)
                                    inputBuf.putFloat(((px shr 8) and 0xFF) / 255.0f)
                                    inputBuf.putFloat((px and 0xFF) / 255.0f)
                                }
                                inputBuf.rewind()

                                val outShape = interp.getOutputTensor(0).shape()
                                val outCount = outShape.fold(1) { acc, v -> acc * v }
                                val outBuf = ByteBuffer
                                    .allocateDirect(outCount * 4)
                                    .order(ByteOrder.nativeOrder())

                                logNative("K3: interpreter.run (outCount=$outCount)")
                                interp.run(inputBuf, outBuf)

                                logNative("K4: readOutput")
                                outBuf.rewind()
                                val outArray = FloatArray(outCount)
                                outBuf.asFloatBuffer().get(outArray)

                                logNative("K5: done (${outArray.size} floats)")
                                val resp = mapOf(
                                    "output" to outArray,
                                    "origWidth" to origW,
                                    "origHeight" to origH,
                                    "scale" to scale,
                                    "padLeft" to padLeft,
                                    "padTop" to padTop
                                )
                                runOnUiThread { result.success(resp) }
                            } catch (e: Throwable) {
                                logNative("RUN_ERROR: ${e.message}")
                                runOnUiThread {
                                    result.error("RUN_ERROR", e.message, e.stackTraceToString())
                                }
                            } finally {
                                canvasBmp?.recycle()
                                scaledBmp?.recycle()
                                srcBmp?.recycle()
                            }
                        }
                    }

                    "dispose" -> executor.execute {
                        try {
                            interpreter?.close()
                            interpreter = null
                            runOnUiThread { result.success(null) }
                        } catch (e: Throwable) {
                            runOnUiThread { result.error("DISPOSE_ERROR", e.message, null) }
                        }
                    }

                    else -> result.notImplemented()
                }
            }
    }

    override fun onDestroy() {
        executor.shutdown()
        interpreter?.close()
        interpreter = null
        super.onDestroy()
    }
}
