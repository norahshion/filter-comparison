"""
フィルタ処理の比較モジュール（Box, Gaussian, Bilateral）

このモジュールは、画像処理で一般的に使用されるBoxFilter、GaussianFilter、
BilateralFilterについて、NumPyによる**手動実装**とOpenCVによる**組み込み関数**の
両方を実装・比較するための機能（画像生成、フィルタ処理、結果の可視化）を提供します。

主な目的:
1. 各フィルタの動作原理（カーネル演算、ガウス分布、空間的・強度的重み）をコードレベルで理解する。
2. 手動実装とOpenCV組み込み関数（cv2.boxFilter, cv2.GaussianBlur, cv2.bilateralFilter）の精度を比較する。
3. 異なるカーネルサイズやパラメータがフィルタ効果に与える影響を視覚的に確認する。
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def create_image():
    """
    黒枠、白い正方形、中央に黒い円、ノイズを含む画像を生成します。

    Returns
    -------
    numpy.ndarray
        生成された100x100のグレースケール画像 (np.uint8)
    """
    image = np.zeros((100, 100), dtype=np.uint8)  # 100x100の黒い画像を作成
    image[20:80, 20:80] = 255  # 白い正方形を描画
    cv2.circle(image, (50, 50), 20, 0, -1)  # 中央に黒い円を描画

    # ノイズを追加
    noise = np.random.randint(-30, 30, image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return image


def box_filter_manual(image, kernel_size=3):
    """
    BoxFilterを手動で実装し、畳み込み演算によって画像を平滑化します。

    BoxFilterの動作原理:
    1. 各画素について、カーネルサイズ分の周囲の画素値の平均を計算します。
    2. カーネルの値は全て 1/(kernel_size^2) となり、総和は 1 に正規化されます。

    Parameters
    ----------
    image : numpy.ndarray
        入力画像（グレースケール）
    kernel_size : int, optional
        フィルタのサイズ(デフォルトは3)

    Returns
    -------
    numpy.ndarray
        フィルタ適用後の画像。入力画像と同じ形状と型を持ちます。
    """
    print(f"BoxFilterを適用中... (カーネルサイズ: {kernel_size}x{kernel_size})")

    # カーネルを作成（全て同じ値）
    kernel_value = 1.0 / (kernel_size ** 2)  # 例：3x3なら1/9
    kernel = np.full((kernel_size, kernel_size), kernel_value)

    print(f"カーネル:\n{kernel}\n")

    # 境界処理のためパディングを追加
    pad = kernel_size // 2
    padded_image = np.pad(image, pad, mode='reflect')  # リフレクトパディングを使用

    filtered_image = np.zeros_like(image)  # 出力画像を初期化

    # 各画素について畳み込み演算実行
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[i:i + kernel_size, j:j + kernel_size]  # カーネルサイズの領域を抽出
            filtered_image[i, j] = (np.sum(region.astype(np.float64) * kernel))  # 要素ごとの積を計算し合計

    return filtered_image


def box_filter_opencv(image, kernel_size=3):
    """
    OpenCVのcv2.boxFilterを使用してBoxFilterを適用します。

    Parameters
    ----------
    image : numpy.ndarray
        入力画像（グレースケール）
    kernel_size : int, optional
        フィルタのサイズ(デフォルトは3)

    Returns
    -------
    numpy.ndarray
        OpenCVによってフィルタ適用後の画像
    """
    print(f"OpenCV BoxFilterを適用中... (カーネルサイズ: {kernel_size}x{kernel_size})")
    filtered_image = cv2.boxFilter(image, -1, (kernel_size, kernel_size))  # depth=-1 は入力画像と同じ深度（型）を使用
    return filtered_image


def compute_sigma_from_kernel_size(kernel_size: int) -> float:
    """
    GaussianBlur の sigma をカーネルサイズから計算します。

    Notes
    -----
    OpenCV で sigmaX=0 のときに内部で用いられる近似式に合わせる目的
    厳密一致ではないが比較時の差を小さくできます
    """
    return 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8


def gaussian_filter_manual(image, kernel_size=3, sigma=None):
    """
    GaussianFilter を手動実装し、畳み込みにより画像を平滑化します。

    Gaussian の原理:
    - ガウス分布に従う重みを用いて周囲画素の加重平均を計算します。
    - カーネルは正規化され、総和は 1 になります。

    Parameters
    ----------
    image : numpy.ndarray
        入力画像（グレースケール）
    kernel_size : int, optional
        カーネルのサイズ (奇数、デフォルト 3)
    sigma : float | None, optional
        ガウス分布の標準偏差。None の場合は OpenCV に近い経験式で算出

    Returns
    -------
    numpy.ndarray
        フィルタ適用後の画像。入力画像と同じ形状と型を持ちます。
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size は奇数である必要があります")

    # sigma 未指定時は OpenCV の内部に近い経験式で設定
    if sigma is None:
        sigma = compute_sigma_from_kernel_size(kernel_size)

    print(f"GaussianFilter を適用中... (ksize: {kernel_size}x{kernel_size}, sigma: {sigma:.3f})")

    # ===== 1Dガウスカーネルの生成 =====
    # カーネルの半径を計算（例：kernel_size=5ならradius=2）
    radius = kernel_size // 2

    # 中心からの距離を計算（例：[-2, -1, 0, 1, 2]）
    # 数値安定性確保のためfloat64を使用
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    print(f"距離配列 x: {x}")

    # 1Dガウス分布の重みを計算: exp(-(x²)/(2σ²))
    g1d = np.exp(-(x ** 2) / (2 * sigma ** 2))
    print(f"1Dガウス重み g1d: {g1d}")

    # 正規化（合計を1にする）
    g1d /= g1d.sum()
    print(f"正規化後 g1d: {g1d}")
    print(f"1D重みの合計: {g1d.sum():.6f}")

    # ===== 2Dガウスカーネルの生成 =====
    # 外積（outer product）で2Dカーネルを作成
    # 1Dガウスを縦方向と横方向に掛け合わせる
    kernel = np.outer(g1d, g1d)  # 外積で2Dガウスカーネルを生成
    print(f"2Dカーネル（外積後）:\n{kernel}")

    # 念のため再正規化（2Dカーネルの合計を1にする）
    kernel /= kernel.sum()
    print(f"カーネル(抜粋、合計={kernel.sum():.6f}):\n{kernel}\n")

    # 畳み込み時にカーネルが画像外に出るのを防ぐためパディング
    pad = radius
    padded_image = cv2.copyMakeBorder(
        image,
        pad,
        pad,
        pad,
        pad,
        borderType=cv2.BORDER_REFLECT_101,
    )
    filtered_image = np.zeros_like(image)

    # 畳み込み
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[i:i + kernel_size, j:j + kernel_size]  # カーネルサイズの領域を抽出
            filtered_pixel = float(np.sum(region.astype(np.float64) * kernel))  # 要素ごとの積を計算し合計
            filtered_image[i, j] = np.uint8(np.clip(np.rint(filtered_pixel), 0, 255))  # 浮動小数点値を 0-255 の画素値 (uint8) に変換

    return filtered_image


def gaussian_filter_opencv(image, kernel_size=3, sigma=None):
    """
    OpenCV の cv2.GaussianBlur を使用して GaussianFilter を適用します。

    Parameters
    ----------
    image : numpy.ndarray
        入力画像（グレースケール）
    kernel_size : int, optional
        カーネルサイズ (奇数)
    sigma : float | None, optional
        標準偏差。None の場合は自動（0 指定）。

    Returns
    -------
    numpy.ndarray
        OpenCV によるフィルタ適用後の画像
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size は奇数である必要があります")
    sigmaX = compute_sigma_from_kernel_size(kernel_size) if sigma is None else float(sigma)
    print(f"OpenCV GaussianBlur を適用中... (ksize: {kernel_size}x{kernel_size}, sigmaX: {sigmaX})")
    filtered_image = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigmaX,
        borderType=cv2.BORDER_REFLECT_101,
    )

    return filtered_image


def calculate_spatial_weights(kernel_size, sigma_spatial):
    # k-k の座標グリッドを作成
    center = kernel_size // 2
    # i, j は中心からの相対座標
    i = np.arange(kernel_size) - center
    j = np.arange(kernel_size) - center

    # 距離の二乗行列 (d^2 = i^2 + j^2)
    # i.reshape(-1, 1) は列ベクトル、j.reshape(1, -1) は行ベクトル
    distance_sq = i.reshape(-1, 1) ** 2 + j.reshape(1, -1) ** 2

    # 空間的重みを計算
    spatial_weights = np.exp(-distance_sq / (2 * sigma_spatial ** 2)).astype(np.float32)
    return spatial_weights


def bilateral_filter_manual(image, kernel_size=5, sigma_spatial=50, sigma_intensity=50):
    """
    Bilateral Filterを手動で実装し、エッジを保持しながらノイズを除去します。

    Bilateral Filterの動作原理:
    1. 空間的重み: 距離に基づく重み（ガウシアン関数）
    2. 強度重み: 画素値の差に基づく重み（ガウシアン関数）
    3. 両方の重みの積を使用してフィルタリングを行う
    4. エッジ付近では強度重みが小さくなるため、エッジが保持される

    Parameters
    ----------
    image : numpy.ndarray
        入力画像（グレースケール）
    kernel_size : int, optional
        フィルタのサイズ(デフォルトは5)
    sigma_spatial : float, optional
        空間的重みの標準偏差(デフォルトは50)
    sigma_intensity : float, optional
        強度重みの標準偏差(デフォルトは50)

    Returns
    -------
    numpy.ndarray
        フィルタ適用後の画像。入力画像と同じ形状と型を持ちます。
    """
    print(f"Bilateral Filterを適用中... (カーネルサイズ: {kernel_size}x{kernel_size})")
    print(f"空間的重み σ_s: {sigma_spatial}, 強度重み σ_r: {sigma_intensity}")

    # 境界処理のためパディングを追加
    pad = kernel_size // 2
    padded_image = cv2.copyMakeBorder(image, pad, pad, pad, pad,
                                      borderType=cv2.BORDER_REFLECT_101)  # OpenCVのデフォルトに近いBORDER_REFLECT_101を使用

    filtered_image = np.zeros_like(image, dtype=np.float32)

    spatial_weights = calculate_spatial_weights(kernel_size, sigma_spatial)

    # 各画素についてbilateral filterを適用
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            center_pixel = image[i, j]

            # カーネル領域を取得
            region = padded_image[i:i + kernel_size, j:j + kernel_size]

            # 空間的重みを計算（ガウシアン）
            center = kernel_size // 2

            # 強度重みを計算（ガウシアン）
            intensity_diff = region.astype(np.float32) - center_pixel
            intensity_weights = np.exp(
                -(intensity_diff ** 2) / (2 * (sigma_intensity * 1.2) ** 2))  # OpenCVの実装に近づけるため、シグマに補正係数(例: 1.2)を適用

            # 総合重みを計算
            total_weights = spatial_weights * intensity_weights

            # 重み付き平均を計算
            weighted_sum = np.sum(region.astype(np.float32) * total_weights)
            weight_sum = np.sum(total_weights)

            if weight_sum > 0:
                filtered_image[i, j] = weighted_sum / weight_sum
            else:
                filtered_image[i, j] = center_pixel

    filtered_image = np.clip(np.round(filtered_image), 0, 255).astype(np.uint8)

    return filtered_image


def bilateral_filter_opencv(image, kernel_size=5, sigma_spatial=50, sigma_intensity=50):
    """
    OpenCVのcv2.bilateralFilterを使用してBilateral Filterを適用します。

    Parameters
    ----------
    image : numpy.ndarray
        入力画像（グレースケール）
    kernel_size : int, optional
        フィルタのサイズ(デフォルトは5)
    sigma_spatial : float, optional
        空間的重みの標準偏差(デフォルトは50)
    sigma_intensity : float, optional
        強度重みの標準偏差(デフォルトは50)

    Returns
    -------
    numpy.ndarray
        OpenCVによってフィルタ適用後の画像
    """
    print(f"OpenCV Bilateral Filterを適用中... (カーネルサイズ: {kernel_size}x{kernel_size})")
    print(f"空間的重み σ_s: {sigma_spatial}, 強度重み σ_r: {sigma_intensity}")
    filtered_image = cv2.bilateralFilter(image, kernel_size, sigma_intensity, sigma_spatial)
    return filtered_image


def visualize_filter_effect(original, box, gaussian, bilateral, kernel_size):
    """
    フィルタ適用前、適用後、およびそれらの差分画像をプロットし、効果を可視化します。

    Parameters
    ----------
    original : numpy.ndarray
        フィルタ適用前の元画像（グレースケール）
    filtered : numpy.ndarray
        フィルタ適用後の画像。
    kernel_size : int
        使用したカーネルサイズ。

    Returns
    -------
    None
        グラフウィンドウを表示するだけで明示的な値は返しません (plt.show()を使用)
    """
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))

    for i in range(3):
        # 元画像
        axes[i, 0].imshow(original, cmap='gray')
        axes[i, 0].set_title('Original Image')
        axes[i, 0].axis('off')

    # フィルタ適用後の画像
    axes[0, 1].imshow(box, cmap='gray')
    axes[0, 1].set_title(f'BoxFilter Applied ({kernel_size}x{kernel_size})')
    axes[0, 1].axis('off')

    # 差分（変化量）
    # フィルタ適用による画素値の変化（ノイズ除去やエッジのぼかし）を可視化
    # cv2.absdiffで絶対値の差分を計算し変化が大きいほど明るく（熱い色）表示
    diff = cv2.absdiff(original, box)
    axes[0, 2].imshow(diff, cmap='hot')  # 'hot'カラーマップで変化量をヒートマップ表示
    axes[0, 2].set_title('Difference (Changes)')
    axes[0, 2].axis('off')

    # フィルタ適用後の画像
    axes[1, 1].imshow(gaussian, cmap='gray')
    axes[1, 1].set_title(f'GaussianFilter Applied ({kernel_size}x{kernel_size})')
    axes[1, 1].axis('off')

    # 差分（変化量）
    # フィルタ適用による画素値の変化（ノイズ除去やエッジのぼかし）を可視化
    # cv2.absdiffで絶対値の差分を計算し変化が大きいほど明るく（熱い色）表示
    diff = cv2.absdiff(original, gaussian)
    axes[1, 2].imshow(diff, cmap='hot')  # 'hot'カラーマップで変化量をヒートマップ表示
    axes[1, 2].set_title('Difference (Changes)')
    axes[1, 2].axis('off')

    # フィルタ適用後の画像
    axes[2, 1].imshow(bilateral, cmap='gray')
    axes[2, 1].set_title(f'BilateralFilter Applied ({kernel_size}x{kernel_size})')
    axes[2, 1].axis('off')

    # 差分（変化量）
    # フィルタ適用による画素値の変化（ノイズ除去やエッジのぼかし）を可視化
    # cv2.absdiffで絶対値の差分を計算し変化が大きいほど明るく（熱い色）表示
    diff = cv2.absdiff(original, bilateral)
    axes[2, 2].imshow(diff, cmap='hot')  # 'hot'カラーマップで変化量をヒートマップ表示
    axes[2, 2].set_title('Difference (Changes)')
    axes[2, 2].axis('off')

    plt.tight_layout()
    plt.show()


def compare_kernel_sizes(image):
    """
        異なるカーネルサイズ（3x3、5x5、7x7）を使用したBoxFilterの
        手動実装とOpenCV実装の結果を並べて比較プロットします。

        Parameters
        ----------
        image : numpy.ndarray
            入力画像（グレースケール）

        Returns
        -------
        None
            比較グラフウィンドウを表示するだけで、値を返しません (plt.show()を使用)
        """
    kernel_sizes = [3, 5, 7]

    fig, axes = plt.subplots(2, len(kernel_sizes) * 3 + 1, figsize=(40, 8))  # 2行 x (カーネルサイズ数 + 1列) のサブプロットを作成

    # 左端の列に元画像を配置
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('Original')
    axes[0, 0].axis('off')

    axes[1, 0].imshow(image, cmap='gray')
    axes[1, 0].set_title('Original')
    axes[1, 0].axis('off')

    # 各カーネルサイズでフィルタを適用し結果をプロット
    for i, kernel_size in enumerate(kernel_sizes):
        # 手動実装
        box_filtered_manual = box_filter_manual(image, kernel_size)
        axes[0, i + 1].imshow(box_filtered_manual, cmap='gray')
        axes[0, i + 1].set_title(f'BoxManual {kernel_size}x{kernel_size}')
        axes[0, i + 1].axis('off')

        gaussian_filtered_manual = gaussian_filter_manual(image, kernel_size)
        axes[0, i + 4].imshow(gaussian_filtered_manual, cmap='gray')
        axes[0, i + 4].set_title(f'GaussianManual {kernel_size}x{kernel_size}')
        axes[0, i + 4].axis('off')

        bilateral_filtered_manual = bilateral_filter_manual(image, kernel_size)
        axes[0, i + 7].imshow(bilateral_filtered_manual, cmap='gray')
        axes[0, i + 7].set_title(f'BilateralManual {kernel_size}x{kernel_size}')
        axes[0, i + 7].axis('off')

        # OpenCV実装
        box_filtered_opencv = box_filter_opencv(image, kernel_size)
        axes[1, i + 1].imshow(box_filtered_opencv, cmap='gray')
        axes[1, i + 1].set_title(f'BoxOpenCV {kernel_size}x{kernel_size}')
        axes[1, i + 1].axis('off')

        gaussian_filtered_opencv = gaussian_filter_opencv(image, kernel_size)
        axes[1, i + 4].imshow(gaussian_filtered_opencv, cmap='gray')
        axes[1, i + 4].set_title(f'GaussianOpenCV {kernel_size}x{kernel_size}')
        axes[1, i + 4].axis('off')

        bilateral_filtered_opencv = bilateral_filter_opencv(image, kernel_size)
        axes[1, i + 7].imshow(bilateral_filtered_opencv, cmap='gray')
        axes[1, i + 7].set_title(f'BilateralOpenCV {kernel_size}x{kernel_size}')
        axes[1, i + 7].axis('off')

    plt.tight_layout()
    plt.show()


def main():
    """
    各Filterの実装を確認するためのメイン実行関数。

        この関数は以下の処理を順に実行:
        1. テスト用の画像を作成
        2. 手動実装のFilter（3x3）を適用し、結果を可視化
        3. 異なるカーネルサイズ（3, 5, 7）での効果を比較
        4. 手動実装とOpenCV実装の結果を比較し、精度を確認
        5. 元画像とフィルタ後の画像をファイルに保存

        Returns
        -------
        None
        """
    # create_imageで画像を作成
    print("1. 画像を作成中...")
    image = create_image()
    print(f"画像サイズ: {image.shape}")
    print(f"画素値の範囲: {image.min()} - {image.max()}")
    print()

    # 元画像を表示
    plt.figure(figsize=(6, 6))
    plt.imshow(image, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    plt.show()

    # 基本的なBoxFilterの適用
    print("2. 基本的な各Filter適用（3x3）")
    box_filtered_3x3 = box_filter_manual(image, kernel_size=3)
    gaussian_filtered_3x3 = gaussian_filter_manual(image, kernel_size=3)
    bilateral_filtered_3x3 = bilateral_filter_manual(image, kernel_size=5, sigma_spatial=50, sigma_intensity=50)
    print()

    # フィルタの効果を可視化
    print("3. フィルタの効果を可視化...")
    visualize_filter_effect(image, box_filtered_3x3, gaussian_filtered_3x3, bilateral_filtered_3x3, 3)
    print()

    # 異なるカーネルサイズでの比較
    print("4. 異なるカーネルサイズでの比較...")
    compare_kernel_sizes(image)
    print()

    # OpenCVとの比較
    print("5. 手動実装とOpenCV実装の比較...")
    box_manual_result = box_filter_manual(image, 5)
    box_opencv_result = box_filter_opencv(image, 5)
    gaussian_manual_result = gaussian_filter_manual(image, 5)
    gaussian_opencv_result = gaussian_filter_opencv(image, 5)
    bilateral_manual_result = bilateral_filter_manual(image, 5)
    bilateral_opencv_result = bilateral_filter_opencv(image, 5)

    # 結果の差分を確認
    box_diff = cv2.absdiff(box_manual_result, box_opencv_result)
    gaussian_diff = cv2.absdiff(gaussian_manual_result, gaussian_opencv_result)
    bilateral_diff = cv2.absdiff(bilateral_manual_result, bilateral_opencv_result)
    print(f"\nBoxFilter：手動実装とOpenCV実装の最大差分: {box_diff.max()}" + f", 平均差分: {box_diff.mean()}")
    print(f"GaussianFilter：手動実装とOpenCV実装の最大差分: {gaussian_diff.max()}" + f", 平均差分: {gaussian_diff.mean()}")
    print(f"BilateralFilter：手動実装とOpenCV実装の最大差分: {bilateral_diff.max()}" + f", 平均差分: {bilateral_diff.mean()}\n")

    if box_diff.max() <= 1:  # 1画素以下の差分は許容範囲
        print("✅ BoxFilter：手動実装とOpenCV実装の結果がほぼ一致しました！")
    else:
        print("⚠️ BoxFilter：手動実装とOpenCV実装に大きな差異があります")

    if gaussian_diff.max() <= 1:  # 1画素以下の差分は許容範囲
        print("✅ GaussianFilter：手動実装とOpenCV実装の結果がほぼ一致しました！")
    else:
        print("⚠️ GaussianFilter：手動実装とOpenCV実装に大きな差異があります")

    if bilateral_diff.max() <= 1:  # 1画素以下の差分は許容範囲
        print("✅ BilateralFilter：手動実装とOpenCV実装の結果がほぼ一致しました！")
    else:
        print("⚠️ BilateralFilter：手動実装とOpenCV実装に大きな差異があります")

    # 結果を保存
    cv2.imwrite('original_image.jpg', image)
    cv2.imwrite('box_filtered_3x3.jpg', box_filtered_3x3)
    cv2.imwrite('gaussian_filtered_3x3.jpg', gaussian_filtered_3x3)
    cv2.imwrite('bilateral_filtered_3x3.jpg', bilateral_filtered_3x3)
    print("\n結果を保存しました:")
    print("- original_image.jpg (元画像)")
    print("- box_filtered_3x3.jpg (3x3ボックスフィルタ適用後)")
    print("- gaussian_filtered_3x3.jpg (3x3ガウシアンフィルタ適用後)")
    print("- bilateral_filtered_3x3.jpg (3x3バイラテラルフィルタ適用後)")


if __name__ == "__main__":
    main()
