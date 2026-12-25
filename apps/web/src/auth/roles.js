// Roles (KD-12), ordered like the API's ROLE_RANK: each role includes the ones before it.
export const ROLES = ["user", "model_manager", "admin"];

export const ROLE_LABELS = {
  user: "Kullanıcı",
  model_manager: "Model yöneticisi",
  admin: "Yönetici",
};

export function hasRole(userRole, required) {
  const have = ROLES.indexOf(userRole);
  const need = ROLES.indexOf(required);
  return have >= 0 && need >= 0 && have >= need;
}

// Main menu. ``minRole`` hides an entry from lower roles; the API enforces the same rule.
export const MENU = [
  { to: "/", label: "Genel bakış", minRole: "user", end: true },
  { to: "/circuits", label: "Devre", minRole: "user" },
  { to: "/jobs", label: "İşler", minRole: "user" },
  { to: "/compare", label: "Karşılaştırma", minRole: "user" },
  { to: "/history", label: "Geçmiş", minRole: "user" },
  { to: "/models", label: "Modeller", minRole: "model_manager" },
  { to: "/admin/users", label: "Kullanıcılar", minRole: "admin" },
];

export function menuFor(role) {
  return MENU.filter((item) => hasRole(role, item.minRole));
}
