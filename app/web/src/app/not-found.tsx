import Link from "next/link";

export default function NotFound() {
  return (
    <div className="mx-auto flex w-full max-w-[68ch] flex-col gap-3 px-4 py-16">
      <h1 className="font-serif text-h1 font-medium text-ink">Page not found</h1>
      <p className="text-body text-ink-2">This address does not match a page in the workbench.</p>
      <Link href="/" className="w-fit text-ui font-semibold text-ink underline underline-offset-2">
        Go to Analyze
      </Link>
    </div>
  );
}
