# Safe R8 / ProGuard keep rules — preserves Retrofit/Gson DTOs & local history models

-keep class com.hems.secadafedhar.network.** { *; }
-keep class com.hems.secadafedhar.ml.NormConfig { *; }
-keep class com.hems.secadafedhar.data.** { *; }

-keepattributes Signature, InnerClasses, EnclosingMethod
-keepattributes RuntimeVisibleAnnotations, RuntimeVisibleParameterAnnotations
-keepclassmembers,allowshrinking,allowobfuscation interface * {
    @retrofit2.http.* <methods>;
}
-dontwarn okio.**
-dontwarn okhttp3.**
-dontwarn retrofit2.**
