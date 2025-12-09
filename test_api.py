import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import art3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button


# Класс для хранения параметров системы
class System:
    def __init__(self):
        self.pulley_y = 0.0  # положение блока (для левой системы)
        self.y = 0.0  # положение груза (для левой системы)
        self.y1 = 0.0  # положение левого груза (для правой системы)
        self.y2 = 0.0  # положение правого груза (для правой системы)
        self.v = 0.0  # скорость
        self.a = 0.0  # ускорение


# Основной класс симулятора
class PhysicsSimulator3D:

    def __init__(self):
        # Параметры левого блока (подвижный блок)
        self.left_m_block = 2.0  # масса блока
        self.left_m_weight = 1.0  # масса груза
        self.left_R = 0.3  # радиус шкива
        self.left_rope_force = self.left_m_weight * 9.81  # сила у  левого троса

        # Параметры правого блока (неподвижный блок)
        self.right_m_block = 2.0  # масса блока
        self.right_m_weight1 = 1.0  # масса груза слева
        self.right_m_weight2 = 1.0  # масса груза справа
        self.right_R = 0.3  # радиус шкива

        # Физические параметры
        self.g = 9.81  # ускорение свободного падения
        self.dt = 0.05  # шаг времени для симуляции

        # Состояния систем
        self.left_system = System()
        self.right_system = System()

        # Управление физикой
        self.physics_enabled = False
        self.paused = False

        # Параметры камеры
        self.elev = 20  # угол возвышения
        self.azim = -45  # азимутальный угол
        self.camera_distance = 1.0  # дистанция камеры

        # Секундомер для лабораторной работы
        self.stopwatch_time = 0.0  # текущее время секундомера в секундах
        self.stopwatch_running = False  # запущен ли секундомер
        self.stopwatch_start_time = 0.0  # время начала отсчета

        # Начальные значения для полного сброса (используем позже для ползунков)
        self._default_params = {
            "left_m_block": self.left_m_block,
            "left_m_weight": self.left_m_weight,
            "left_R": self.left_R,
            "left_rope_force": self.left_rope_force,
            "right_m_weight1": 1.0,
            "right_m_weight2": 1.0,
            "right_R": 0.3,
        }

        # Будут заполнены в create_controls
        self.sliders_left = []
        self.sliders_right = []
        self.default_values_left = {}
        self.default_values_right = {}

        # Начальные условия
        self._reset_simulation()

    def _reset_simulation(self):
        """Сброс симуляции к начальным условиям"""
        # Левая система (подвижный блок)
        self.left_system.pulley_y = 0.0
        self.left_system.y = 0.0
        self.left_system.v = 0.0
        self.left_system.a = 0.0

        # Правая система (неподвижный блок)
        self.right_system.pulley_y = 0.0
        self.right_system.y1 = 0.0  # позиция левого груза
        self.right_system.y2 = 0.0  # позиция правого груза
        self.right_system.v = 0.0
        self.right_system.a = 0.0

    def _update_stopwatch(self):
        """Обновление секундомера"""
        # Обновляем секундомер, если он запущен
        if self.stopwatch_running:
            # Время обновляется через draw_frame, который вызывается с интервалом
            pass

    def _calculate_physics(self):
        """Расчет физики движения для обеих систем"""
        if not self.physics_enabled or self.paused:
            return

        # ЛЕВАЯ СИСТЕМА: Подвижный блок с грузом
        total_mass_left = self.left_m_block + self.left_m_weight
        net_force_left = -self.left_rope_force + self.left_m_weight * self.g
        self.left_system.a = net_force_left / total_mass_left

        # Интегрирование скорости и положения
        self.left_system.v += self.left_system.a * self.dt
        self.left_system.pulley_y += self.left_system.v * self.dt

        # Ограничение движения
        if self.left_system.pulley_y > 0.85:
            self.left_system.pulley_y = 0.85
            self.left_system.v = 0.0
            self.left_system.a = 0.0
        elif self.left_system.pulley_y < -0.25:
            self.left_system.pulley_y = -0.25
            self.left_system.v = 0.0
            self.left_system.a = 0.0

        # ПРАВАЯ СИСТЕМА: Неподвижный блок (один груз поднимается, другой опускается)
        force_difference = (self.right_m_weight2 - self.right_m_weight1) * self.g
        total_mass_right = self.right_m_weight1 + self.right_m_weight2

        if total_mass_right > 0:
            self.right_system.a = force_difference / total_mass_right
        else:
            self.right_system.a = 0

        # Интегрирование
        self.right_system.v += self.right_system.a * self.dt
        self.right_system.y1 += self.right_system.v * self.dt  # левый груз
        self.right_system.y2 -= self.right_system.v * self.dt  # правый груз

        # Ограничение движения
        max_height = 2.0
        if (self.right_system.y1 > max_height or self.right_system.y1 < -max_height or
                self.right_system.y2 > max_height or self.right_system.y2 < -max_height):
            self.right_system.y1 = np.clip(self.right_system.y1, -max_height, max_height)
            self.right_system.y2 = np.clip(self.right_system.y2, -max_height, max_height)
            self.right_system.v = 0.0
            self.right_system.a = 0.0
        # Ограничение движения для правой системы
        max_height_right = 0.15  # Максимальная высота
        min_height_right = -0.15  # Минимальная высота

        if self.right_system.y1 > max_height_right:
            self.right_system.y1 = max_height_right
            self.right_system.v = 0.0
            self.right_system.a = 0.0
        elif self.right_system.y1 < min_height_right:
            self.right_system.y1 = min_height_right
            self.right_system.v = 0.0
            self.right_system.a = 0.0

        if self.right_system.y2 > max_height_right:
            self.right_system.y2 = max_height_right
            self.right_system.v = 0.0
            self.right_system.a = 0.0
        elif self.right_system.y2 < min_height_right:
            self.right_system.y2 = min_height_right
            self.right_system.v = 0.0
            self.right_system.a = 0.0

    def _on_key_press(self, event):
        """Обработчик нажатия клавиш"""
        # Управление физикой
        if event.key == ' ':
            self.physics_enabled = not self.physics_enabled
            self.paused = False
            print(f"Физика {'включена' if self.physics_enabled else 'выключена'}")

        elif event.key == 'p':
            if self.physics_enabled:
                self.paused = not self.paused
                print(f"Физика {'на паузе' if self.paused else 'продолжена'}")

        elif event.key and event.key.lower() in ('r', 'к'):
            # Полный сброс: возвращаем параметры и ползунки к исходным значениям
            self._reset_all_with_sliders()
            print("Симуляция полностью сброшена к исходным значениям")

        # Управление камерой
        elif event.key == 'up':
            self.elev += 5

        elif event.key == 'down':
            self.elev -= 5

        elif event.key == 'left':
            self.azim -= 5

        elif event.key == 'right':
            self.azim += 5

    def _on_mouse_press(self, event):
        """Обработчик нажатия мыши для информации"""
        if event.inaxes == self.ax:
            print(f"Клик в позиции: x={event.xdata:.2f}, y={event.ydata:.2f}")

    def _draw_cylinder_y(self, ax, center, radius, height, color='lightgray', resolution=50):
        """Рисует цилиндр параллельный оси Y"""
        y = np.linspace(0, height, 2)
        theta = np.linspace(0, 2 * np.pi, resolution)
        theta_grid, y_grid = np.meshgrid(theta, y)

        x_grid = center[0] + radius * np.cos(theta_grid)
        z_grid = center[2] + radius * np.sin(theta_grid)
        y_grid = center[1] + y_grid - height / 2

        ax.plot_surface(x_grid, y_grid, z_grid, color=color, alpha=0.8,
                        edgecolor='black', linewidth=0.5)

    def _draw_pulley_y(self, ax, center, radius, thickness=0.1, color='lightgray'):
        """Рисует шкив параллельный оси Y"""
        self._draw_cylinder_y(ax, center, radius, thickness, color)

        theta = np.linspace(0, 2 * np.pi, 50)
        y_val = center[1]

        x_outer = center[0] + radius * np.cos(theta)
        z_outer = center[2] + radius * np.sin(theta)
        y_outer = np.full_like(theta, y_val)

        ax.plot(x_outer, y_outer, z_outer, color='black', linewidth=2)

        x_inner = center[0] + (radius - 0.02) * np.cos(theta)
        z_inner = center[2] + (radius - 0.02) * np.sin(theta)
        y_inner = np.full_like(theta, y_val)

        ax.plot(x_inner, y_inner, z_inner, color='darkgray', linewidth=1)

    def _draw_box(self, ax, center, size, color='dimgray'):
        """Рисует 3D коробку"""
        x, y, z = center
        dx, dy, dz = size

        vertices = np.array([
            [x - dx / 2, y - dy / 2, z - dz / 2],
            [x + dx / 2, y - dy / 2, z - dz / 2],
            [x + dx / 2, y + dy / 2, z - dz / 2],
            [x - dx / 2, y + dy / 2, z - dz / 2],
            [x - dx / 2, y - dy / 2, z + dz / 2],
            [x + dx / 2, y - dy / 2, z + dz / 2],
            [x + dx / 2, y + dy / 2, z + dz / 2],
            [x - dx / 2, y + dy / 2, z + dz / 2]
        ])

        faces = [
            [vertices[0], vertices[1], vertices[2], vertices[3]],
            [vertices[4], vertices[5], vertices[6], vertices[7]],
            [vertices[0], vertices[1], vertices[5], vertices[4]],
            [vertices[2], vertices[3], vertices[7], vertices[6]],
            [vertices[0], vertices[3], vertices[7], vertices[4]],
            [vertices[1], vertices[2], vertices[6], vertices[5]]
        ]

        ax.add_collection3d(Poly3DCollection(faces, facecolors=color, linewidths=1, edgecolors='black', alpha=0.8))

    def _draw_rope(self, ax, start, end, color='black', width=2):
        """Рисует веревку"""
        ax.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]],
                color=color, linewidth=width)

    def _draw_rope_around_pulley(self, ax, pulley_center, radius, start_angle, end_angle, color='black', width=2):
        """Рисует веревку, огибающую шкив"""
        theta = np.linspace(start_angle, end_angle, 30)
        x = pulley_center[0] + radius * np.cos(theta)
        y = np.full_like(theta, pulley_center[1])
        z = pulley_center[2] + radius * np.sin(theta)

        ax.plot(x, y, z, color=color, linewidth=width)

    def _draw_left(self, ax, sys):
        """Визуализация левой системы"""
        top_z = 1.4

        pulley_cx = -0.9
        pulley_cy = 0.0
        pulley_cz = top_z - 0.6 - sys.pulley_y

        self._draw_pulley_y(ax, (pulley_cx, pulley_cy, pulley_cz), self.left_R)

        # Координаты верхней части блока
        mass_z = pulley_cz - self.left_R * 2  # Позиция блока по оси Z
        mass_size = (1.75, 1.75, 1.75)  # Размеры блока

        # Текст сверху блока
        ax.text(pulley_cx - 1, pulley_cy, mass_size[2] + 0.2,
                f"Подвижный блок", fontsize=10, va='bottom')
        ax.text(pulley_cx - 1, pulley_cy, mass_size[2] + 0.1,
                f"m_block={self.left_m_block:.2f} kg", fontsize=9, va='bottom')
        ax.text(pulley_cx - 1, pulley_cy, mass_size[2],
                f"v={sys.v:.2f} m/s  a={sys.a:.2f} m/s²", fontsize=9, va='bottom')

        # Трос, который остаётся неподвижным
        self._draw_rope(ax,
                        (pulley_cx - self.left_R, pulley_cy, pulley_cz),
                        (pulley_cx - self.left_R, pulley_cy, top_z))

        # Трос, который поднимается с грузом
        self._draw_rope(ax,
                        (pulley_cx + self.left_R, pulley_cy, pulley_cz),
                        (pulley_cx + self.left_R, pulley_cy, top_z))

        # Трос, который соединяет груз и шкив
        self._draw_rope(ax,
                        (pulley_cx, pulley_cy, pulley_cz - self.left_R),
                        (pulley_cx, pulley_cy, pulley_cz - self.left_R * 2))

        self._draw_rope_around_pulley(ax, (pulley_cx, pulley_cy, pulley_cz),
                                      self.left_R, np.pi / 4, 3 * np.pi / 4)

        mass_size = (0.3, 0.3, 0.3)
        mass_floor = (0.5, 0.5, 0.1)
        mass_z = pulley_cz - self.left_R * 2
        self._draw_box(ax, (pulley_cx, pulley_cy, mass_z - mass_size[2] / 2), mass_size, 'steelblue')

        # Потолок
        self._draw_box(ax, (pulley_cx - self.left_R, pulley_cy, top_z + mass_floor[2] / 2), mass_floor, 'steelblue')

        self._draw_rope(ax,
                        (pulley_cx, pulley_cy, pulley_cz - self.left_R),
                        (pulley_cx, pulley_cy, mass_z + mass_size[2]))

        # ВЕКТОР СИЛЫ ТЯЖЕСТИ ГРУЗА (вниз)
        mass_center = (pulley_cx, pulley_cy, mass_z - mass_size[2] / 2)
        force_gravity = self.left_m_weight * self.g

        # Масштабируем вектор для визуализации
        scale = 0.05  # коэффициент масштабирования

        # Рисуем вектор силы тяжести (красный)
        ax.quiver(mass_center[0], mass_center[1], mass_center[2] - mass_size[2] / 2,
                  0, 0, -force_gravity * scale,
                  color='red', linewidth=2, arrow_length_ratio=0.2,
                  label=f'F_тяж={force_gravity:.1f} N')

        # ВЕКТОР СИЛЫ НАТЯЖЕНИЯ ТРОСА (вверх)
        force_tension = self.left_rope_force
        ax.quiver(pulley_cx + self.left_R, pulley_cy, top_z,
                  0, 0, force_tension * scale,
                  color='green', linewidth=2, arrow_length_ratio=0.2,
                  label=f'F_натяж={force_tension:.1f} N')

    def _draw_right(self, ax, sys):
        """Визуализация правой системы"""
        top_z = 1.4
        pulley_cx = 0.9
        pulley_cy = 0.0
        pulley_cz = top_z - 0.9

        self._draw_pulley_y(ax, (pulley_cx, pulley_cy, pulley_cz), self.right_R)

        # Левый груз (красный)
        mass_size = (0.3, 0.3, 0.3)
        mass1_z = pulley_cz - self.right_R - mass_size[2] / 2 + sys.y1
        self._draw_box(ax, (pulley_cx - self.right_R, pulley_cy, mass1_z - mass_size[2] / 2), mass_size, 'red')

        # Правый груз (синий)
        mass2_z = pulley_cz - self.right_R - mass_size[2] / 2 + sys.y2
        self._draw_box(ax, (pulley_cx + self.right_R, pulley_cy, mass2_z - mass_size[2] / 2), mass_size, 'blue')

        # Левый трос (к красному грузу)
        self._draw_rope(ax,
                        (pulley_cx - self.right_R, pulley_cy, pulley_cz),
                        (pulley_cx - self.right_R, pulley_cy, mass1_z))

        # Правый трос (к синему грузу)
        self._draw_rope(ax,
                        (pulley_cx + self.right_R, pulley_cy, pulley_cz),
                        (pulley_cx + self.right_R, pulley_cy, mass2_z))

        # Трос от шкифа к потолку
        self._draw_rope(ax,
                        (pulley_cx, pulley_cy, pulley_cz + self.right_R),
                        (pulley_cx, pulley_cy, pulley_cz + self.right_R * 2))

        mass_floor = (0.5, 0.5, 0.1)

        # Потолок
        self._draw_box(ax, (pulley_cx, pulley_cy, pulley_cz + self.right_R * 2 + mass_floor[2] / 2), mass_floor,
                       'steelblue')

        # Обводка шкива
        self._draw_rope_around_pulley(ax, (pulley_cx, pulley_cy, pulley_cz),
                                      self.right_R, np.pi / 4, 3 * np.pi / 4)

        # Информация
        ax.text(pulley_cx - 0.5, pulley_cy, 1.95, f"Неподвижный блок", fontsize=10, va='bottom')
        ax.text(pulley_cx - 0.5, pulley_cy, 1.85,
                f"m1={self.right_m_weight1:.1f}kg m2={self.right_m_weight2:.1f}kg", fontsize=9, va='bottom')
        ax.text(pulley_cx - 0.5, pulley_cy, 1.75,
                f"v={sys.v:.2f} m/s  a={sys.a:.2f} m/s²", fontsize=9, va='bottom')

        scale = 0.03

        # ВЕКТОРЫ ДЛЯ ЛЕВОГО ГРУЗА (красного)
        mass1_center = (pulley_cx - self.right_R, pulley_cy, mass1_z)
        force_gravity1 = self.right_m_weight1 * self.g
        force_tension1 = force_gravity1 + self.right_m_weight1 * sys.a

        # Сила тяжести
        ax.quiver(mass1_center[0], mass1_center[1], mass1_center[2] - mass_size[2] / 2,
                  0, 0, -force_gravity1 * scale,
                  color='darkred', linewidth=2, arrow_length_ratio=0.2)

        # Сила натяжения
        ax.quiver(mass1_center[0], mass1_center[1], mass1_center[2],
                  0, 0, force_tension1 * scale,
                  color='lime', linewidth=2, arrow_length_ratio=0.2)

        # ВЕКТОРЫ ДЛЯ ПРАВОГО ГРУЗА (синего)
        mass2_center = (pulley_cx + self.right_R, pulley_cy, mass2_z)
        force_gravity2 = self.right_m_weight2 * self.g
        force_tension2 = force_gravity2 - self.right_m_weight2 * sys.a

        # Сила тяжести
        ax.quiver(mass2_center[0], mass2_center[1], mass2_center[2] - mass_size[2] / 2,
                  0, 0, -force_gravity2 * scale,
                  color='darkblue', linewidth=2, arrow_length_ratio=0.2)

        # Сила натяжения
        ax.quiver(mass2_center[0], mass2_center[1], mass2_center[2],
                  0, 0, force_tension2 * scale,
                  color='cyan', linewidth=2, arrow_length_ratio=0.2)

    def _draw_ruler(self, ax, x_pos, y_pos, z_min, z_max, label="Высота (м)"):
        """Рисует вертикальную линейку так, чтобы нулевая отметка была внизу (по оси Z)"""
        # Основная линия линейки (вертикальная вдоль оси Z)
        ax.plot([x_pos, x_pos], [y_pos, y_pos], [z_min, z_max],
                color='black', linewidth=2.5)

        # Разметка: считаем ноль внизу (z_min) и ведем отсчет вверх
        step = 0.1  # шаг делений в метрах
        total_height = z_max - z_min
        z_values = np.arange(0, total_height + step, step)  # 0 соответствует z_min

        for rel_val in z_values:
            z_val = z_min + rel_val  # фактическая координата по оси Z
            if z_val > z_max + 1e-9:
                break

            # Основные деления (каждые 0.5 м) - длиннее
            if abs(rel_val % 0.5) < 0.01:
                tick_length = 0.08
                # Подписываем метки от нуля внизу
                if abs(rel_val % 1.0) < 0.01:  # целые метры
                    ax.text(x_pos + 0.1, y_pos, z_val, f'{rel_val:.1f}',
                            fontsize=8, va='center', ha='left', weight='bold')
                else:  # 0.5 метра
                    ax.text(x_pos + 0.1, y_pos, z_val, f'{rel_val:.1f}',
                            fontsize=7, va='center', ha='left')
            # Средние деления (каждые 0.2 м)
            elif abs(rel_val % 0.2) < 0.01:
                tick_length = 0.05
            # Мелкие деления (каждые 0.1 м)
            else:
                tick_length = 0.03

            # Рисуем деление перпендикулярно оси Z (горизонтально вдоль X)
            ax.plot([x_pos, x_pos + tick_length], [y_pos, y_pos], [z_val, z_val],
                    color='black', linewidth=1.5)

        # Подпись линейки
        mid_z = (z_min + z_max) / 2
        ax.text(x_pos + 0.15, y_pos, mid_z, label,
                fontsize=9, rotation=90, va='center', ha='left',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    def draw_frame(self, frame):
        """
        Отрисовка одного кадра анимации
        Оптимизированная версия - перерисовываем только при необходимости
        """
        # Очищаем только оси, не всю фигуру (это быстрее)
        self.ax.clear()

        # Расчет физики
        self._calculate_physics()

        # Отрисовка систем
        self._draw_left(self.ax, self.left_system)
        self._draw_right(self.ax, self.right_system)

        # Добавляем вертикальную линейку
        # Размещаем её рядом с осью Z, от 0 до максимальной высоты
        self._draw_ruler(self.ax, x_pos=-0.1, y_pos=0.0, z_min=-1, z_max=2.0)

        # Настройки графика (делаем один раз, не каждый кадр)
        self.ax.set_xlim(-2, 2)
        self.ax.set_ylim(-1, 1)
        self.ax.set_zlim(-1, 2)
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')

        # Убрать все деления на осях
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_zticks([])

        # Убрать сетку
        self.ax.grid(False)
        # Устанавливаем параметры камеры
        self.ax.view_init(elev=self.elev, azim=self.azim)

        # Применяем дистанцию камеры
        self.ax.dist = 10 * self.camera_distance

        # Обновляем секундомер - увеличиваем время только если он запущен
        # Это нужно для лабораторной работы, чтобы можно было засекать время вручную
        if self.stopwatch_running:
            # Увеличиваем время секундомера на шаг времени анимации (dt)
            # dt - это интервал между кадрами анимации, преобразованный в секунды
            self.stopwatch_time += self.dt

        # Статус в заголовке с секундомером
        status = "ВКЛ" if self.physics_enabled else "ВЫКЛ"
        pause_status = " (ПАУЗА)" if self.paused else ""
        # Добавляем секундомер в заголовок
        stopwatch_status = "Идет" if self.stopwatch_running else "Стоп"
        stopwatch_str = f" | Секундомер: {self.stopwatch_time:.2f} с ({stopwatch_status})"
        self.ax.set_title(
            f'3Д симуляция механических систем | Физика: {status}{pause_status}{stopwatch_str}',
            fontsize=16, y=1)

        self.ax.grid(True, alpha=0.3)

        # Добавляем информацию об управлении
        control_info = (
            "УПРАВЛЕНИЕ ФИЗИКОЙ:\n"
            "ПРОБЕЛ - вкл/выкл физики\n"
            "R (англ) / К (рус) - сброс всей симуляции\n\n"
            f"Левая система:\n"
            f"  a={self.left_system.a:.2f} m/s²\n"
            f"  v={self.left_system.v:.2f} m/s\n"
            f"  pos={self.left_system.pulley_y:.2f} m\n\n"
            f"Правая система:\n"
            f"  a={self.right_system.a:.2f} m/s²\n"
            f"  v={self.right_system.v:.2f} m/s\n"
            f"  y1={self.right_system.y1:.2f} m\n"
            f"  y2={self.right_system.y2:.2f} m"
        )

        self.ax.text(-3.0, -2.2, 0.5, control_info,
                     fontsize=7, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    def create_controls(self):
        """
        Создание элементов управления (слайдеры, кнопки) в окне симуляции
        Эта функция создает все ползунки для изменения параметров системы
        """
        # === ПАНЕЛЬ УПРАВЛЕНИЯ ДЛЯ ЛЕВОГО БЛОКА ===
        # Задаем размеры и позиции для слайдеров
        panel_width = 0.18  # ширина панели со слайдерами
        panel_x_left = 0.15  # позиция левого края левой панели (от 0 до 1)
        panel_x_right = 0.72  # позиция левого края правой панели (от 0 до 1)
        slider_h = 0.03  # высота каждого слайдера
        gap = 0.05  # расстояние между слайдерами
        pos_y = 0.85  # начальная позиция по Y (сверху вниз)

        sliders_left = []
        sliders_right = []
        # Сохраняем начальные значения для сброса
        default_values_left = {}  # словарь для хранения начальных значений левых слайдеров
        default_values_right = {}  # словарь для хранения начальных значений правых слайдеров

        def add_slider_left(label, vmin, vmax, initial, on_change):
            """
            Функция для добавления слайдера в левую панель
            label - название слайдера
            vmin, vmax - минимальное и максимальное значения
            initial - начальное значение
            on_change - функция, которая вызывается при изменении значения
            """
            nonlocal pos_y  # используем переменную pos_y из внешней области видимости
            # Создаем область для слайдера на фигуре
            ax_s = self.fig.add_axes([panel_x_left, pos_y, panel_width, slider_h])
            # Создаем сам слайдер
            s = Slider(ax_s, label, vmin, vmax, valinit=initial)
            # Привязываем функцию изменения значения
            s.on_changed(lambda val: (on_change(val), None))
            # Сохраняем начальное значение для сброса
            default_values_left[label] = initial
            # Добавляем слайдер в список для возможности сброса
            sliders_left.append((s, label, initial))  # сохраняем слайдер, метку и начальное значение
            # Сдвигаем позицию вниз для следующего слайдера
            pos_y -= gap

        def add_slider_right(label, vmin, vmax, initial, on_change):
            """
            Функция для добавления слайдера в правую панель
            Аналогична add_slider_left, но размещает слайдер справа
            """
            nonlocal pos_y
            ax_s = self.fig.add_axes([panel_x_right, pos_y, panel_width, slider_h])
            s = Slider(ax_s, label, vmin, vmax, valinit=initial)
            s.on_changed(lambda val: (on_change(val), None))
            # Сохраняем начальное значение для сброса
            default_values_right[label] = initial
            # Добавляем слайдер в список для возможности сброса
            sliders_right.append((s, label, initial))  # сохраняем слайдер, метку и начальное значение
            pos_y -= gap

        # === Слайдеры для левого блока ===
        # Сбрасываем позицию Y для начала размещения слайдеров
        pos_y = 0.85
        # Слайдер для изменения массы блока (в килограммах)
        add_slider_left("Масса блока (левый)", 0.1, 5.0, self.left_m_block,
                        lambda v: setattr(self, "left_m_block", v))

        # Слайдер для изменения массы груза (в килограммах)
        add_slider_left("Масса груза (левый)", 0.1, 5.0, self.left_m_weight,
                        lambda v: setattr(self, "left_m_weight", v))

        # Слайдер для изменения силы тяги (в ньютонах)
        # Сила тяги - это сила, приложенная к тросу сверху
        add_slider_left("Сила тяги (левый)", 0.1, 50.0, self.left_rope_force,
                        lambda v: setattr(self, "left_rope_force", v))

        # Слайдер для изменения радиуса шкива (в метрах)
        add_slider_left("r (левый шкив)", 0.1, 1.0, self.left_R,
                        lambda v: setattr(self, "left_R", v))

        # === Кнопка сброса для левого блока ===
        # Создаем область для кнопки сброса внизу левой панели)

        def do_reset_left(_):
            """
            Функция сброса для левого блока
            Сбрасывает все слайдеры к начальным значениям по умолчанию и перезапускает симуляцию
            """
            try:
                # Сбрасываем все слайдеры левой панели к начальным значениям
                for s, label, default_val in sliders_left:
                    s.set_val(default_val)  # устанавливаем начальное значение
                # Также сбрасываем параметры симулятора к начальным значениям
                self.left_m_block = 2.0
                self.left_m_weight = 1.0
                self.left_R = 0.3
                self.left_rope_force = self.left_m_weight * 9.81
                # Сбрасываем состояние симуляции
                self._reset_simulation()
                print("Левый блок сброшен к значениям по умолчанию")
                # Принудительно обновляем отображение
                self.fig.canvas.draw_idle()
            except Exception as e:
                print(f"Ошибка при сбросе левого блока: {e}")


        # === Слайдеры для правого блока (неподвижный блок) ===
        # Сбрасываем позицию Y для правой панели
        pos_y = 0.85
        # Слайдер для изменения массы левого груза (красный груз)
        add_slider_right("Масса груза слева", 0.1, 5.0, self.right_m_weight1,
                         lambda v: setattr(self, "right_m_weight1", v))

        # Слайдер для изменения массы правого груза (синий груз)
        add_slider_right("Масса груза справа", 0.1, 5.0, self.right_m_weight2,
                         lambda v: setattr(self, "right_m_weight2", v))

        # Слайдер для изменения радиуса правого шкива
        add_slider_right("R (правый шкив)", 0.1, 1.0, self.right_R,
                         lambda v: setattr(self, "right_R", v))


        def do_reset_right(_):
            """
            Функция сброса для правого блока
            Сбрасывает все слайдеры правой панели к начальным значениям по умолчанию и перезапускает симуляцию
            """
            try:
                # Сбрасываем все слайдеры правой панели к начальным значениям
                for s, label, default_val in sliders_right:
                    s.set_val(default_val)  # устанавливаем начальное значение
                # Также сбрасываем параметры симулятора к начальным значениям
                self.right_m_weight1 = 1.0
                self.right_m_weight2 = 1.0
                self.right_R = 0.3
                # Сбрасываем состояние симуляции
                self._reset_simulation()
                print("Правый блок сброшен к значениям по умолчанию")
                # Принудительно обновляем отображение
                self.fig.canvas.draw_idle()
            except Exception as e:
                print(f"Ошибка при сбросе правого блока: {e}")


        # Сохраняем слайдеры для доступа из других методов
        self.sliders_left = sliders_left
        self.sliders_right = sliders_right
        self.default_values_left = default_values_left
        self.default_values_right = default_values_right

    def _reset_all_with_sliders(self):
        """
        Полный сброс:
        - возвращаем параметры к исходным значениям
        - сбрасываем слайдеры к их начальным (valinit)
        - обновляем состояние симуляции
        """
        # Вернуть числовые параметры
        self.left_m_block = self._default_params["left_m_block"]
        self.left_m_weight = self._default_params["left_m_weight"]
        self.left_R = self._default_params["left_R"]
        self.left_rope_force = self._default_params["left_rope_force"]
        self.right_m_weight1 = self._default_params["right_m_weight1"]
        self.right_m_weight2 = self._default_params["right_m_weight2"]
        self.right_R = self._default_params["right_R"]

        # Сбросить положения/скорости систем
        self._reset_simulation()

        # Сбросить визуальные элементы, если они уже созданы
        for slider, label, default_val in getattr(self, "sliders_left", []):
            slider.set_val(default_val)
        for slider, label, default_val in getattr(self, "sliders_right", []):
            slider.set_val(default_val)

        # Обновить отрисовку, если фигура уже существует
        if hasattr(self, "fig"):
            self.fig.canvas.draw_idle()


if __name__ == "__main__":
    # --- ОКНО СИМУЛЯЦИИ ---
    # Создаем большое окно для симуляции с элементами управления
    fig_sim = plt.figure("3D-симуляция механических систем", figsize=(16, 10))
    ax_sim = fig_sim.add_subplot(111, projection='3d')

    # Создаём симулятор
    sim = PhysicsSimulator3D()
    sim.fig = fig_sim
    sim.ax = ax_sim

    # Подключаем обработчики событий
    fig_sim.canvas.mpl_connect('key_press_event', sim._on_key_press)
    fig_sim.canvas.mpl_connect('button_press_event', sim._on_mouse_press)

    # Создаем элементы управления (слайдеры)
    sim.create_controls()

    # --- КНОПКИ HELP И ПОЯСНЕНИЕ В УГЛАХ ОКНА ---
    # Кнопка HELP в левом верхнем углу
    ax_btn_help = plt.axes([0.01, 0.95, 0.08, 0.04], figure=fig_sim)
    btn_help = Button(ax_btn_help, "HELP")

    # Кнопка ПОЯСНЕНИЕ в правом верхнем углу
    ax_btn_info = plt.axes([0.91, 0.95, 0.08, 0.04], figure=fig_sim)
    btn_info = Button(ax_btn_info, "Пояснение")

    # Кнопка АВТОРЫ по центру сверху
    ax_btn_authors = plt.axes([0.455, 0.95, 0.09, 0.04], figure=fig_sim)
    btn_authors = Button(ax_btn_authors, "Авторы")

    # --- СЕКУНДОМЕР ДЛЯ ЛАБОРАТОРНОЙ РАБОТЫ ---
    # Кнопки секундомера в правом нижнем углу
    ax_stopwatch_start = plt.axes([0.85, 0.02, 0.05, 0.04], figure=fig_sim)
    ax_stopwatch_stop = plt.axes([0.91, 0.02, 0.05, 0.04], figure=fig_sim)
    ax_stopwatch_reset = plt.axes([0.79, 0.02, 0.05, 0.04], figure=fig_sim)

    btn_stopwatch_start = Button(ax_stopwatch_start, "Старт")
    btn_stopwatch_stop = Button(ax_stopwatch_stop, "Стоп")
    btn_stopwatch_reset = Button(ax_stopwatch_reset, "Сброс")


    # Функции для секундомера (для лабораторной работы)
    def start_stopwatch(event):
        """
        Запуск секундомера
        Эта функция запускает отсчет времени для проведения измерений
        """
        if not sim.stopwatch_running:
            sim.stopwatch_running = True
            print("Секундомер запущен - начинаем замер времени")


    def stop_stopwatch(event):
        """
        Остановка секундомера
        Останавливает отсчет времени, но не сбрасывает значение
        Можно использовать для паузы или фиксации времени измерения
        """
        if sim.stopwatch_running:
            sim.stopwatch_running = False
            print(f"Секундомер остановлен. Зафиксированное время: {sim.stopwatch_time:.2f} с")


    def reset_stopwatch(event):
        """
        Сброс секундомера
        Обнуляет время и останавливает секундомер
        Используется для начала нового измерения
        """
        sim.stopwatch_time = 0.0
        sim.stopwatch_running = False
        print("Секундомер сброшен - готов к новому измерению")


    btn_stopwatch_start.on_clicked(start_stopwatch)
    btn_stopwatch_stop.on_clicked(stop_stopwatch)
    btn_stopwatch_reset.on_clicked(reset_stopwatch)

    # --- ВСПЛЫВАЮЩИЕ ОКНА ДЛЯ HELP И ПОЯСНЕНИЯ ---
    help_fig = None     # Ссылка на окно help
    info_fig = None     # Ссылка на окно info
    authors_fig = None  # Ссылка на окно authors


    def show_help(event):
        """Показ окна HELP"""
        global help_fig
        if help_fig is not None:
            try:
                plt.close(help_fig)
            except Exception:
                pass

        help_fig = plt.figure("HELP - Справка", figsize=(8, 6))
        ax_help = help_fig.add_subplot(111)
        ax_help.axis("off")

        help_text = (
            "=== СПРАВКА ПО УПРАВЛЕНИЮ ===\n\n"
            "УПРАВЛЕНИЕ ФИЗИКОЙ:\n"
            "  ПРОБЕЛ — включить / выключить физику\n"
            "  P — пауза / продолжить\n"
            "  R (англ) / К (рус) — сброс симуляции\n\n"
            "УПРАВЛЕНИЕ КАМЕРОЙ:\n"
            "  ← → — поворот камеры влево/вправо\n"
            "  ↑ ↓ — поворот камеры вверх/вниз\n\n"
            "СЛАЙДЕРЫ:\n"
            "  Используйте ползунки слева и справа для изменения:\n"
            "  - Массы блоков и грузов\n"
            "  - Силы тяги\n"
            "  - Радиусов шкивов\n\n"
            "СЕКУНДОМЕР:\n"
            "  Используйте кнопки в правом нижнем углу:\n"
            "  - Старт — запустить секундомер\n"
            "  - Стоп — остановить секундомер\n"
            "  - Сброс — обнулить секундомер\n"
            "  Время отображается в заголовке окна симуляции\n\n"
            "Для проведения лабораторной работы используйте секундомер\n"
            "для измерения времени движения объектов."
        )
        ax_help.text(0.05, 0.95, help_text, va="top", fontsize=11,
                     family='monospace', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue"))

        # Убрали кнопку закрытия - закрываем через крестик на окне
        # Используем non-blocking режим для всплывающих окон
        help_fig.canvas.draw()
        plt.show(block=False)


    def show_info(event):
        """Показ окна с пояснением"""
        global info_fig
        if info_fig is not None:
            try:
                plt.close(info_fig)
            except Exception:
                pass

        info_fig = plt.figure("Пояснение к лабораторной работе", figsize=(8, 6))
        ax_info = info_fig.add_subplot(111)
        ax_info.axis("off")

        info_text = (
            "=== ПОЯСНЕНИЕ К ЛАБОРАТОРНОЙ РАБОТЕ ===\n\n"
            "ОПИСАНИЕ СИСТЕМ:\n\n"
            "1. ЛЕВАЯ СИСТЕМА — Подвижный блок:\n"
            "   - Блок может двигаться вверх и вниз\n"
            "   - На блок действует сила тяжести груза\n"
            "   - Сила тяги приложена к тросу сверху\n"
            "   - Используйте слайдеры для изменения параметров\n\n"
            "2. ПРАВАЯ СИСТЕМА — Неподвижный блок:\n"
            "   - Блок закреплен неподвижно\n"
            "   - Два груза соединены через блок\n"
            "   - Грузы движутся в противоположных направлениях\n"
            "   - Движение зависит от разности масс грузов\n\n"
            "ПРОВЕДЕНИЕ ЭКСПЕРИМЕНТА:\n"
            "1. Установите нужные параметры с помощью слайдеров\n"
            "2. Нажмите ПРОБЕЛ для запуска физики\n"
            "3. Запустите секундомер кнопкой 'Старт'\n"
            "4. Наблюдайте за движением объектов\n"
            "5. Остановите секундомер кнопкой 'Стоп' при необходимости\n"
            "6. Запишите результаты измерений\n"
            "7. Используйте кнопку 'Сброс' для повторного эксперимента\n\n"
            "ФИЗИЧЕСКИЕ ПАРАМЕТРЫ:\n"
            "   - Ускорение свободного падения: g = 9.81 м/с²\n"
            "   - Все силы рассчитываются по законам Ньютона\n"
            "   - Учитывается масса блоков и грузов\n"
        )
        ax_info.text(0.05, 0.95, info_text, va="top", fontsize=10,
                     family='monospace', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow"))

        # Убрали кнопку закрытия - закрываем через крестик на окне
        # Используем non-blocking режим для всплывающих окон
        info_fig.canvas.draw()
        plt.show(block=False)


    def show_authors(event):
        """Показ окна с авторами"""
        global authors_fig
        if authors_fig is not None:
            try:
                plt.close(authors_fig)
            except Exception:
                pass

        authors_fig = plt.figure("Авторы", figsize=(6, 4))
        ax_auth = authors_fig.add_subplot(111)
        ax_auth.axis("off")

        authors_text = (
            "=== АВТОРЫ ПРОЕКТА ===\n\n"
            "Долгушин Егор ПМ-43\n"
            "Петров Андрей ПМ-43\n"
            "Калашников Артём ПМ-43"
        )
        ax_auth.text(0.05, 0.95, authors_text, va="top", fontsize=12,
                     family='monospace', bbox=dict(boxstyle="round,pad=0.5", facecolor="lavender"))

        authors_fig.canvas.draw()
        plt.show(block=False)


    # Привязываем кнопки
    btn_help.on_clicked(show_help)
    btn_info.on_clicked(show_info)
    btn_authors.on_clicked(show_authors)


    # Функции для секундомера (секундомер теперь отображается в заголовке окна симуляции)
    def start_stopwatch_updated(event):
        """Запуск секундомера"""
        if not sim.stopwatch_running:
            sim.stopwatch_running = True
            print("Секундомер запущен - начинаем замер времени")


    def stop_stopwatch_updated(event):
        """Остановка секундомера"""
        if sim.stopwatch_running:
            sim.stopwatch_running = False
            print(f"Секундомер остановлен. Зафиксированное время: {sim.stopwatch_time:.2f} с")


    def reset_stopwatch_updated(event):
        """Сброс секундомера"""
        sim.stopwatch_time = 0.0
        sim.stopwatch_running = False
        print("Секундомер сброшен - готов к новому измерению")


    # Привязываем кнопки секундомера
    btn_stopwatch_start.on_clicked(start_stopwatch_updated)
    btn_stopwatch_stop.on_clicked(stop_stopwatch_updated)
    btn_stopwatch_reset.on_clicked(reset_stopwatch_updated)

    # --- АНИМАЦИЯ ---
    # Увеличиваем interval для уменьшения нагрузки (было 30, стало 50)
    # Это уменьшит лаги, но анимация будет чуть медленнее
    anim = animation.FuncAnimation(
        fig_sim,
        sim.draw_frame,
        frames=10_000,
        interval=50,  # Увеличено с 30 до 50 для уменьшения лагов
        blit=False,
        repeat=True
    )

    # Используем интерактивный режим для работы кнопок
    plt.ion()  # Включаем интерактивный режим

    plt.tight_layout()

    # Показываем окно симуляции
    fig_sim.show()

    # Основной цикл для работы программы
    plt.show(block=True)  # Блокирующий показ для работы кнопок












