import { describe, expect, it } from "vitest";
import { hasRole, menuFor } from "./roles.js";

describe("roles", () => {
  it("ranks roles like the API", () => {
    expect(hasRole("admin", "model_manager")).toBe(true);
    expect(hasRole("model_manager", "admin")).toBe(false);
    expect(hasRole("user", "user")).toBe(true);
    expect(hasRole(undefined, "user")).toBe(false);
  });

  it("shows each role only its menu entries", () => {
    const labels = (role) => menuFor(role).map((item) => item.to);
    expect(labels("user")).not.toContain("/models");
    expect(labels("user")).not.toContain("/admin/users");
    expect(labels("model_manager")).toContain("/models");
    expect(labels("model_manager")).not.toContain("/admin/users");
    expect(labels("admin")).toEqual(expect.arrayContaining(["/models", "/admin/users"]));
  });
});
