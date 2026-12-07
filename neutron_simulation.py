import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import openmc


def find_cross_sections() -> str:
    """Находит файл cross_sections.xml через переменную окружения или стандартные пути."""
    env_xs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if env_xs and os.path.isfile(env_xs):
        return env_xs

    search_roots = [
        p for p in [os.getcwd(), "/content", "/root", "/opt", "/usr/local"] if os.path.exists(p)
    ]
    for root in search_roots:
        for dirpath, _, filenames in os.walk(root):
            if "cross_sections.xml" in filenames:
                found_path = os.path.join(dirpath, "cross_sections.xml")
                os.environ["OPENMC_CROSS_SECTIONS"] = found_path
                return found_path

    raise FileNotFoundError(
        "Не найден файл cross_sections.xml. Укажите путь к нему в переменной окружения OPENMC_CROSS_SECTIONS."
    )


def run_simulation(batches: int = 20, particles: int = 50000, output_image: str = "neutron_spectrum.png") -> None:
    """Запускает расчёт нейтронов в воде и строит график энергетического спектра."""
    xs_path = find_cross_sections()
    print(f"Используются ядерные данные: {xs_path}")

    # Удаляем старые файлы statepoint перед новым расчётом
    for old_file in glob.glob("statepoint.*.h5") + glob.glob("summary.h5"):
        os.remove(old_file)

    # 1. Материал: вода (H1 и O16)
    water = openmc.Material(name="water")
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.set_density("g/cm3", 1.0)
    materials = openmc.Materials([water])

    # 2. Геометрия: сфера радиусом 50 см
    sphere = openmc.Sphere(r=50.0, boundary_type="vacuum")
    cell = openmc.Cell(fill=water, region=-sphere)
    geometry = openmc.Geometry([cell])

    # 3. Источник нейтронов (14.06 МэВ) и число нейтронов
    settings = openmc.Settings()
    source = openmc.IndependentSource()
    source.space = openmc.stats.Point((0.0, 0.0, 0.0))
    source.angle = openmc.stats.Isotropic()
    source.energy = openmc.stats.Discrete([14.06e6], [1.0])
    settings.source = source

    settings.run_mode = "fixed source"
    settings.batches = batches
    settings.particles = particles  # Всего batches * particles нейтронов

    # 4. Счётчик потока нейтронов по энергетическим группам
    energy_bins = np.logspace(1, np.log10(20e6), 25)
    energy_filter = openmc.EnergyFilter(energy_bins)

    tally = openmc.Tally(name="neutron_spectrum")
    tally.filters = [energy_filter]
    tally.scores = ["flux"]
    tallies = openmc.Tallies([tally])

    # 5. Экспорт XML и запуск OpenMC
    model = openmc.Model(
        geometry=geometry,
        materials=materials,
        settings=settings,
        tallies=tallies,
    )
    model.export_to_xml()
    openmc.run()

    # 6. Чтение результатов и построение графика
    statepoint_files = sorted(glob.glob("statepoint.*.h5"))
    if not statepoint_files:
        raise RuntimeError("Расчёт завершился, но файл statepoint.*.h5 не создан.")

    with openmc.StatePoint(statepoint_files[-1]) as sp:
        tally_result = sp.get_tally(name="neutron_spectrum")
        flux = tally_result.mean.flatten()
        err = tally_result.std_dev.flatten()

    energies = 0.5 * (energy_bins[:-1] + energy_bins[1:])
    total_neutrons = batches * particles

    plt.figure(figsize=(8, 5))
    plt.errorbar(energies, flux, yerr=err, fmt="o-", capsize=3)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Энергия нейтронов, эВ")
    plt.ylabel("Поток нейтронов (отн. ед.)")
    plt.title(f"Спектр нейтронов в воде ({total_neutrons:,} нейтронов)")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_image, dpi=200)
    print(f"График сохранён в файл: {output_image}")
    plt.show()


if __name__ == "__main__":
    run_simulation(batches=20, particles=50000, output_image="neutron_spectrum.png")
