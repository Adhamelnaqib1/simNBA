/**
 * The city a page shows a team by when it shows no nickname. "Los Angeles" alone does not say which
 * of the two teams is meant, so the Lakers and the Clippers read "LA Lakers" and "LA Clippers" (the
 * data spells the city both "LA" and "Los Angeles"). The team picker keeps the full city and name.
 */
export function cityName(team: { readonly city: string; readonly name: string }): string {
  const laCity = team.city === "LA" || team.city === "Los Angeles";
  if (laCity && (team.name === "Lakers" || team.name === "Clippers")) return `LA ${team.name}`;
  return team.city;
}
