# frozen_string_literal: true

# Run the standard Jekyll CLI with Markdown exports enabled for build and serve.
# The github-pages gem disables loading the site's _plugins directory.
require "jekyll"
require "nokogiri"
require "open3"
require "uri"

Jekyll::Hooks.register :site, :post_read do |site|
  site.pages.each do |page|
    next unless %w[.md .markdown].include?(page.ext)
    next if page.data["sitemap"] == false

    page.data["markdown_url"] = page.url.sub(/\/$/, "/index.html").sub(/\.html\z/, ".md")
  end
end

# Export the rendered article, so include_relative, tabs, URLs and example
# scripts stay in sync with what readers see, even with JavaScript disabled.
def article_markdown(page)
  doc = Nokogiri::HTML(page.output, nil, "UTF-8")
  article = doc.at_css("main")
  url = doc.at_css('link[rel="canonical"]')["href"]
  article.css("script, style, a.anchor, svg, button, .tab, .animation-toolbar, picture source").remove
  article.css("a.pair").each do |pair|
    pair.css("img").each do |img|
      link = Nokogiri::XML::Node.new("a", doc)
      link["href"] = img["src"]
      link.content = img["alt"]
      pair.add_previous_sibling(link)
      pair.add_previous_sibling(" ")
    end
    pair.remove
  end
  article.css("details").each { |node| node.name = "div" }
  article.css("summary").each { |node| node.name = "p" }
  article.css("pre").each do |pre|
    wrapper = pre.ancestors.find { |node| node["class"].to_s.include?("language-") }
    language = wrapper && wrapper["class"][/language-([\w+-]+)/, 1]
    code = Nokogiri::XML::Node.new("code", doc)
    code["class"] = "language-#{language || 'text'}"
    code.content = pre.text
    pre.remove_attribute("class")
    pre.children = code
  end
  article.css("[href], [src]").each do |node|
    attr = node["href"] ? "href" : "src"
    node[attr] = URI.join(url, node[attr]).to_s
  end
  article.css("th, td").each { |cell| cell.remove_attribute("style") }
  article.css("red").each { |node| node.name = "strong" }
  article.css("picture").each { |node| node.name = "div" }
  markdown, error, status = Open3.capture3("pandoc", "-f", "html", "-t", "gfm-raw_html",
                                           "--wrap=none", :stdin_data => article.inner_html)
  raise "Markdown export failed for #{url}: #{error}" unless status.success?

  markdown.gsub!(/^``` (?=\w)/, "```")
  markdown = "# #{page.data['title']}\n\n#{markdown}" unless markdown.start_with?("# ")
  "#{markdown.strip}\n\n[View this guide on the G2S website](#{url})\n"
end

Jekyll::Hooks.register :site, :post_write do |site|
  site.pages.each do |page|
    next unless page.data["markdown_url"]

    path = site.in_dest_dir(page.data["markdown_url"])
    FileUtils.mkdir_p(File.dirname(path))
    File.write(path, article_markdown(page))
  end
end

load Gem.bin_path("jekyll", "jekyll")
