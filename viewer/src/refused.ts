/** An episode that cannot be shown. Its message is for whoever has opened it. */
export class Refused extends Error {
  override name = "Refused";
}
