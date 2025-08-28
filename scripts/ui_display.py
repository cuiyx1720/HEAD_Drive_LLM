import sys
import pandas as pd
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout,
                             QVBoxLayout, QSlider, QLabel, QFileDialog)
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QPushButton, QMessageBox
import re  # 用于提取文件名中的step

class ImageExcelViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LLM_Drive_UI")
        self.setGeometry(100, 100, 800, 600)

        # 初始化变量
        self.image_paths = []
        self.excel_data = None
        self.current_index = 0
        self.step_to_image_map = {}  # 用于存储step值与图片路径的映射关系

        # 创建主界面
        self.main_widget = QWidget()
        self.setCentralWidget(self.main_widget)

        # 创建布局
        self.layout = QVBoxLayout()
        self.main_widget.setLayout(self.layout)

        # 创建图片和文本显示区域
        self.display_layout = QHBoxLayout()
        self.layout.addLayout(self.display_layout)

        # 图片显示区域
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid black;")
        self.display_layout.addWidget(self.image_label, 70)  # 70%宽度

        # 文本显示区域
        self.text_label = QLabel()
        self.text_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.text_label.setWordWrap(True)
        self.text_label.setStyleSheet("border: 1px solid black; padding: 10px;")
        self.display_layout.addWidget(self.text_label, 30)  # 30%宽度

        # 创建滑块控制区域
        self.control_layout = QHBoxLayout()
        self.layout.addLayout(self.control_layout)

        # 滑块
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.valueChanged.connect(self.update_display)
        self.control_layout.addWidget(self.slider)

        # 索引显示
        self.index_label = QLabel("0/0")
        self.control_layout.addWidget(self.index_label)

        # 创建按钮区域
        self.button_layout = QHBoxLayout()
        self.layout.addLayout(self.button_layout)

        # 加载图片按钮
        self.load_images_btn = QPushButton("加载图片")
        self.load_images_btn.clicked.connect(self.load_images)
        self.button_layout.addWidget(self.load_images_btn)

        # 加载Excel按钮
        self.load_excel_btn = QPushButton("加载Excel文件")
        self.load_excel_btn.clicked.connect(self.load_excel)
        self.button_layout.addWidget(self.load_excel_btn)

        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)

    def load_images(self):
        """加载多张图片并提取图片名称中的step值"""
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择图片文件", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.gif)"
        )
        if files:
            self.image_paths = files
            self.step_to_image_map = {}  # 清空映射
            # 根据图片名提取step值，并建立映射关系
            for file in self.image_paths:
                match = re.search(r"step_(\d+)\.png", file)
                if match:
                    step = int(match.group(1))
                    self.step_to_image_map[step] = file
            self.slider.setMaximum(len(self.image_paths) - 1)
            self.update_display(0)

    def load_excel(self):
        """加载Excel文件并检查与图片的step是否匹配"""
        file, _ = QFileDialog.getOpenFileName(
            self, "选择Excel文件", "", "Excel文件 (*.xlsx *.xls)"
        )
        if file:
            try:
                self.excel_data = pd.read_excel(file)
                if len(self.image_paths) > 0 and len(self.excel_data) != len(self.image_paths):
                    self.show_warning("警告", "Excel行数与图片数量不一致！")
            except Exception as e:
                self.show_warning("错误", f"无法读取Excel文件: {str(e)}")

    def update_display(self, index):
        """更新显示内容"""
        self.current_index = index
        self.index_label.setText(f"{index + 1}/{len(self.image_paths)}")

        # 获取当前的step值
        step = self.excel_data.iloc[index]['step'] if self.excel_data is not None else None

        # 显示图片
        if step is not None and step in self.step_to_image_map:
            pixmap = QPixmap(self.step_to_image_map[step])
            if not pixmap.isNull():
                # 缩放图片以适应固定的大小（比如 600x400），而不是根据标签大小调整
                fixed_width = 800
                fixed_height = 600
                scaled_pixmap = pixmap.scaled(
                    fixed_width, fixed_height,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled_pixmap)
            else:
                self.image_label.setText("无法加载图片")

        # 显示Excel文本
        if self.excel_data is not None and index < len(self.excel_data):
            row_data = self.excel_data.iloc[index]
            text = "\n".join([f"{col}: {row_data[col]}" for col in self.excel_data.columns])
            self.text_label.setText(text)
        else:
            self.text_label.setText("没有对应的Excel数据")

    def show_warning(self, title, message):
        """显示警告消息"""
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Warning)
        msg.setWindowTitle(title)
        msg.setText(message)
        msg.exec_()

    def resizeEvent(self, event):
        """窗口大小改变时重新缩放图片（带防抖优化）"""
        super().resizeEvent(event)
        if not self._resize_timer:
            self._resize_timer = QTimer(self)
            self._resize_timer.setSingleShot(True)
        self._resize_timer.stop()
        self._resize_timer.start(100)

    def _safe_update_display(self):
        """防抖后的显示更新"""
        if self.current_index < len(self.image_paths):
            self.update_display(self.current_index)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    viewer = ImageExcelViewer()
    viewer.show()
    sys.exit(app.exec_())
