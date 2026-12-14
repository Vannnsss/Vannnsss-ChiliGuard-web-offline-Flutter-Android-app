package com.chiliguard.app.mobile_app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import io.flutter.FlutterInjector
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.roundToInt

class MainActivity : FlutterActivity() {
    private val channelName = "com.chiliguard.app/yolo"
    private val executor = Executors.newSingleThreadExecutor()

    @Volatile
    private var ortEnv: OrtEnvironment? = null

    @Volatile
    private var ortSession: OrtSession? = null

    @Volatile
    private var logFilePath: String? = null

    private fun logNative(msg: String) {
        try {
            val target = logFilePath?.let { File(it) } ?: File(cacheDir, "chiliguard_debug.log")
            target.appendText("[NATIVE] $msg\n")
        } catch (_: Throwable) {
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
                                logNative("init: mulai")
                                if (ortSession == null) {
                                    val env = OrtEnvironment.getEnvironment()
                                    ortEnv = env
                                    val assetKey = FlutterInjector.instance()
                                        .flutterLoader()
                                        .getLookupKeyForAsset("assets/models/best.onnx")
                                    val modelBytes = assets.open(assetKey).use { it.readBytes() }
                                    val opts = OrtSession.SessionOptions().apply {
                                        setIntraOpNumThreads(1)
                                        setInterOpNumThreads(1)
                                        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)
                                    }
                                    ortSession = env.createSession(modelBytes, opts)
                                }
                                val s = ortSession!!
                                val info = mapOf(
                                    "inputs" to s.inputNames.toList(),
                                    "outputs" to s.outputNames.toList()
                                )
                                logNative("init: OK")
                                runOnUiThread { result.success(info) }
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
                            var inputTensor: OnnxTensor? = null
                            var outputs: OrtSession.Result? = null
                            var srcBmp: Bitmap? = null
                            var scaledBmp: Bitmap? = null
                            var canvasBmp: Bitmap? = null
                            try {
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

                                val directBuf = ByteBuffer
                                    .allocateDirect(3 * planeSize * 4)
                                    .order(ByteOrder.nativeOrder())
                                    .asFloatBuffer()
                                for (i in 0 until planeSize) {
                                    val px = pixels[i]
                                    directBuf.put(i, ((px shr 16) and 0xFF) / 255.0f)
                                    directBuf.put(planeSize + i, ((px shr 8) and 0xFF) / 255.0f)
                                    directBuf.put(2 * planeSize + i, (px and 0xFF) / 255.0f)
                                }
                                directBuf.rewind()

                                val env = ortEnv ?: throw IllegalStateException("Env not initialized")
                                val session = ortSession ?: throw IllegalStateException("Session not initialized")
                                val longShape = longArrayOf(1L, 3L, targetSize.toLong(), targetSize.toLong())

                                logNative("K3: createTensor & session.run")
                                inputTensor = OnnxTensor.createTensor(env, directBuf, longShape)
                                val inputName = session.inputNames.first()
                                outputs = session.run(mapOf(inputName to inputTensor))

                                logNative("K4: readOutput")
                                val outTensor = outputs.get(0) as OnnxTensor
                                val outBuf = outTensor.floatBuffer
                                val outArray = FloatArray(outBuf.remaining())
                                outBuf.get(outArray)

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
                                outputs?.close()
                                inputTensor?.close()
                                canvasBmp?.recycle()
                                scaledBmp?.recycle()
                                srcBmp?.recycle()
                            }
                        }
                    }

                    "getLogcat" -> executor.execute {
                        try {
                            val proc = Runtime.getRuntime().exec(arrayOf("logcat", "-d", "-t", "100"))
                            val text = proc.inputStream.bufferedReader().readText()
                            runOnUiThread { result.success(text) }
                        } catch (e: Throwable) {
                            runOnUiThread { result.success("Logcat error: ${e.message}") }
                        }
                    }

                    "dispose" -> executor.execute {
                        try {
                            ortSession?.close()
                            ortSession = null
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
        ortSession?.close()
        ortSession = null
        super.onDestroy()
    }
}
