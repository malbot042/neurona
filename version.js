// Versión publicada y fecha de la última actualización, comunes a todas las
// páginas. Se cambian a mano en cada publicación.
const VERSION = "2.0.0";
const ACTUALIZADA = "2026-12-27T22:10+01:00";

// fecha: la misma fecha, escrita como 27/12/2026, 22:30.
const fecha = ACTUALIZADA.replace(/^(\d+)-(\d+)-(\d+)T(\d+:\d+).*/, "$3/$2/$1, $4");
document.getElementById("version").innerHTML =
  `Versión ${VERSION} · Última actualización: <time datetime="${ACTUALIZADA}">${fecha}</time>`;
