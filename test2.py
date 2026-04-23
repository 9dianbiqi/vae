import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Input, Dense, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.losses import binary_crossentropy
from tensorflow.keras.datasets import mnist
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.callbacks import EarlyStopping

# 加载MNIST数据集
(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.astype('float32') / 255.  # 归一化训练数据
x_train = x_train.reshape(-1, 28 * 28)  # 将训练数据重塑为一维数组
x_test = x_test.astype('float32') / 255.  # 归一化测试数据
x_test = x_test.reshape(-1, 28 * 28)  # 将测试数据重塑为一维数组

# 参数配置
image_dim = 784  # MNIST图片为28x28像素
hidden_dim = 512  # 隐藏层维度
latent_dim = 2  # 潜在空间维度，方便可视化

# # Encoder1
# input_img = Input(shape=(image_dim,))
# encoded = Dense(hidden_dim, activation='tanh')(input_img)
# z_mean = Dense(latent_dim)(encoded)
# z_log_var = Dense(latent_dim)(encoded)
# # Encoder2
# input_img = Input(shape=(image_dim,))
# 使用ReLU激活函数
# encoded = Dense(hidden_dim, activation='relu')(input_img)
# 添加额外的隐藏层
# encoded = Dense(hidden_dim//2, activation='relu')(encoded)
# z_mean = Dense(latent_dim)(encoded)
# z_log_var = Dense(latent_dim)(encoded)
# Encoder3
input_img = Input(shape=(image_dim,))
# 增加网络复杂度：更多层和更多神经元
# 新增加的一层，神经元数量为上一层两倍
encoded = Dense(hidden_dim * 2, activation='relu')(input_img)
encoded = Dense(hidden_dim, activation='relu')(encoded)
z_mean = Dense(latent_dim)(encoded)
z_log_var = Dense(latent_dim)(encoded)
# 采样函数定义
def sampling(args):
    # 从args中提取出潜在空间的均值（z_mean）和对数方差（z_log_var）
    z_mean, z_log_var = args
    # 计算了潜在变量的批次大小（batch）和维度（dim）
    batch = tf.shape(z_mean)[0]
    dim = tf.shape(z_mean)[1]
    # 生成了形状为(batch, dim)的正态分布随机噪声。
    # 这个噪声被用来添加到潜在空间的均值上，以引入随机性，这是VAE生成模型的一个关键特性
    epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
    # 首先计算标准差（tf.exp(0.5 * z_log_var)），然后将随机噪声epsilon缩放这个标准差，并加到均值z_mean上。
    # 确保了生成的潜在变量不仅反映了编码器学习到的均值，还包含了一定的随机性，这样可以使模型生成多样化的输出
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon

z = Lambda(sampling)([z_mean, z_log_var])  # 采样函数应用

# Decoder
# decoder_h = Dense(hidden_dim, activation='tanh')
# decoder_out = Dense(image_dim, activation='sigmoid')
# decoded = decoder_out(decoder_h(z))
# Decoder2
decoder_h = Dense(hidden_dim, activation='relu')
# 新增加的一层，神经元数量为上一层两倍
decoder_h2 = Dense(hidden_dim * 2, activation='relu')
# MNIST数据集中的图像是灰度图，其像素值在0到1之间，sigmoid激活函数能将输出值压缩到这个范围内，适合用于生成图像
decoder_out = Dense(image_dim, activation='sigmoid')
decoded = decoder_out(decoder_h2(decoder_h(z)))
# VAE的模型
vae = Model(input_img, decoded)

# 定义vae的损失函数

class LossCallback(Callback):
    def on_epoch_end(self, epoch, logs={}):
        print("\nEpoch: {}, 总损失: {:.4f}, 重构损失: {:.4f}, KL损失: {:.4f}"
              .format(epoch, logs['loss'], logs['reconstruction_loss'], logs['kl_loss']))

def vae_loss(x, decoded):
    # 将原始输入数据和重构数据从二维图像转换成一维数组
    x_flat = tf.keras.backend.flatten(x)
    decoded_flat = tf.keras.backend.flatten(decoded)
    # 计算算了重构损失，即模型输出和原始输入之间的差异。
    # 它使用二元交叉熵（binary crossentropy）作为损失度量，然后乘以图像维度（image_dim），以保持损失与像素数目的一致性。
    reconstruction_loss = binary_crossentropy(x_flat, decoded_flat) * image_dim
    # 计算KL散度损失，它衡量潜在表示的分布与标准正态分布之间的差异。
    # z_mean和z_log_var是VAE模型中编码器的输出，分别表示潜在空间中的均值和对数方差。
    kl_loss = 1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
    kl_loss = tf.reduce_sum(kl_loss, axis=-1)
    kl_loss *= -0.5
    # total_loss = reconstruction_loss + kl_loss
    # reconstruction_loss_weight = 1.0
    # 平衡损失权重
    reconstruction_loss_weight = 0.85
    # kl_loss_weight = 0.01
    kl_loss_weight = 0.01
    total_loss = reconstruction_loss_weight * reconstruction_loss + kl_loss_weight * kl_loss
    return total_loss, reconstruction_loss, kl_loss

# 在模型编译时添加损失和度量
def total_vae_loss(x, decoded):
    total_loss, _, _ = vae_loss(x, decoded)
    return total_loss

def reconstruction_loss(x, decoded):
    _, reconstruction_loss, _ = vae_loss(x, decoded)
    return reconstruction_loss

def kl_loss(x, decoded):
    _, _, kl_loss = vae_loss(x, decoded)
    return kl_loss

vae.add_loss(total_vae_loss(input_img, decoded))
vae.add_metric(reconstruction_loss(input_img, decoded), name='reconstruction_loss', aggregation='mean')
vae.add_metric(kl_loss(input_img, decoded), name='kl_loss', aggregation='mean')
# vae.compile(optimizer='adam')
vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001))
# vae.compile(optimizer='rmsprop')

# 使用自定义回调训练模型
early_stopping = EarlyStopping(monitor='loss', patience=5)  # 监控指标为损失值，在停止前等待5个epoch
loss_callback = LossCallback()
vae.fit(x_train, epochs=50, batch_size=128, callbacks=[loss_callback, early_stopping])

# 解码器模型，用于数据可视化
latent_inputs = Input(shape=(latent_dim,))
# decoded_output = decoder_out(decoder_h(latent_inputs))
decoded_output = decoder_out(decoder_h2(decoder_h(latent_inputs)))
decoder_model = Model(latent_inputs, decoded_output)

# 定义潜在空间的可视化函数
def plot_latent_space(decoder, n=30, figsize=15):
    digit_size = 28
    scale = 2.0
    figure = np.zeros((digit_size * n, digit_size * n))
    grid_x = np.linspace(-scale, scale, n)
    grid_y = np.linspace(-scale, scale, n)

    for i, yi in enumerate(grid_x):
        for j, xi in enumerate(grid_y):
            z_sample = np.array([[xi, yi]])
            x_decoded = decoder.predict(z_sample)
            digit = x_decoded[0].reshape(digit_size, digit_size)
            figure[i * digit_size: (i + 1) * digit_size,
                   j * digit_size: (j + 1) * digit_size] = digit

    plt.figure(figsize=(figsize, figsize))
    plt.imshow(figure, cmap='Greys_r')
    plt.show()

plot_latent_space(decoder_model)

def plot_images(original, decoded, n=10):
    plt.figure(figsize=(20, 4))
    for i in range(n):
        # 显示原始图像
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(original[i].reshape(28, 28), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        # 显示重构的图像
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(decoded[i].reshape(28, 28), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    plt.show()

# 使用训练好的VAE重构图像
x_test_encoded = vae.predict(x_test, batch_size=128)
plot_images(x_test, x_test_encoded)

