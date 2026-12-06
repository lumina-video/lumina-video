package com.luminavideo.demo

import android.app.Activity
import android.os.Bundle
import android.util.Log
import androidx.media3.exoplayer.DefaultRenderersFactory
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.exoplayer.mediacodec.MediaCodecSelector
import androidx.media3.exoplayer.mediacodec.MediaCodecUtil
import com.luminavideo.bridge.LuminaVideo

class SelfTestActivity : Activity() {

    companion object {
        private const val TAG = "LuminaSelfTest"

        init {
            System.loadLibrary("lumina_video_android")
        }
    }

    private external fun nativeRun()

    override fun onCreate(savedInstanceState: Bundle?) {
        val selector = MediaCodecSelector { mimeType, secure, tunneling ->
            MediaCodecUtil.getDecoderInfos(mimeType, secure, tunneling)
                .filterNot { it.name.contains("goldfish") }
        }
        LuminaVideo.initWithBuilderFactory(this) { context ->
            val renderers = DefaultRenderersFactory(context)
                .setMediaCodecSelector(selector)
                .setEnableDecoderFallback(true)
            ExoPlayer.Builder(context, renderers)
        }
        super.onCreate(savedInstanceState)
        Thread {
            try {
                nativeRun()
            } catch (e: Throwable) {
                Log.e(TAG, "self test crashed", e)
            }
        }.start()
    }
}
