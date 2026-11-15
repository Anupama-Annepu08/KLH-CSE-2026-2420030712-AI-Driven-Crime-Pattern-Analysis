import { useContext } from "react";
import { FiltersContext } from "../context/filtersContext";

export function useFilters() {
  const value = useContext(FiltersContext);
  if (!value) throw new Error("useFilters must be used inside <FiltersProvider>");
  return value;
}
