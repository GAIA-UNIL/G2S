# frozen_string_literal: true

# Check the rendered Pages artifact without requesting anything from the network.
require "json"
require "nokogiri"
require "pathname"
require "uri"
require "yaml"

root = Pathname(ARGV.fetch(0, "_site")).expand_path
config = YAML.load_file("_config.yml")
base = ARGV.fetch(1, config.fetch("url") + config.fetch("baseurl")) + "/"
files = {}
local_file = lambda do |url|
  uri = URI(url)
  raise "Outside the project: #{url}" unless url.start_with?(base)

  path = root.join(URI::DEFAULT_PARSER.unescape(uri.path.delete_prefix(URI(base).path)))
  path = path.join("index.html") if path.directory?
  raise "Missing target: #{url}" unless path.file?
  path
end
document = lambda do |path|
  files[path] ||= Nokogiri::HTML(path.read, nil, "UTF-8")
end
check_link = lambda do |from, link|
  url = URI.join(from, link)
  next unless url.host == URI(base).host

  path = local_file.call(url.to_s)
  next if url.fragment.to_s.empty? || path.extname != ".html"

  id = URI::DEFAULT_PARSER.unescape(url.fragment)
  raise "Missing fragment from #{from}: #{url}" unless document.call(path).at_xpath("//*[@id=$id]", nil, { "id" => id })
end

urls = Nokogiri::XML(root.join("sitemap.xml").read).remove_namespaces!.css("loc").map(&:text)
raise "Missing or duplicate sitemap URLs" if urls.empty? || urls.uniq != urls
descriptions = {}
titles = {}
exports = 0
urls.each do |url|
  doc = document.call(local_file.call(url))
  raise "Wrong canonical: #{url}" unless doc.at_css('link[rel="canonical"]')&.[]("href") == url
  raise "Expected one heading: #{url}" unless doc.css("h1").size == 1
  title = doc.at_css("title").text.strip
  desc = doc.at_css('meta[name="description"]')["content"].strip
  raise "Missing or duplicate title: #{url}" if title.empty? || titles[title]
  raise "Missing or duplicate description: #{url} and #{descriptions[desc]}" if desc.empty? || descriptions[desc]
  descriptions[desc] = titles[title] = url
  schema = JSON.parse(doc.at_css('script[type="application/ld+json"]').text)
  raise "Unexpected article type: #{url}" if schema["@type"] == "BlogPosting"
  image = local_file.call(doc.at_css('meta[property="og:image"]')["content"])
  raise "Unexpected social image size: #{image}" unless image.binread(8, 16).unpack("NN") == [1200, 630]
  doc.css("[href], [src]").each { |node| check_link.call(url, node["href"] || node["src"]) }

  alternate = doc.at_css('link[type="text/markdown"]')
  next unless alternate

  md = local_file.call(URI.join(url, alternate["href"]).to_s).read
  raise "Unrendered content: #{url}" if md.match?(/\{%|\{\{\s*(?:site|include|page)\.|data:image|<\/?(?:script|button|details|summary)\b/)
  raise "Lost code in #{url}" unless md.scan(/^[ \t]*``` *\w+/).size == doc.css("main pre").size
  exports += 1
end

tasks = YAML.load_file("_data/simulations.yml")
simulations = tasks.values.reject { |task| task["guide_only"] }
catalogue = document.call(root.join("examples.html"))
links = catalogue.css(".task-title").map { |a| URI.join(base, a["href"]).to_s }
expected = simulations.map { |task| "#{base}algorithms/#{task['guide']}.html##{task['anchor']}" }
raise "Catalogue is missing tasks or has duplicate links" unless links.sort == expected.sort && links.uniq == links
simulations.each do |task|
  guide = document.call(root.join("algorithms/#{task['guide']}.html"))
  row = catalogue.at_xpath("//article[.//a[@class='task-title' and @href=$target]]", nil,
                           { "target" => "#{config['baseurl']}/algorithms/#{task['guide']}.html##{task['anchor']}" })
  pairs = row.css("a[data-compare]")
  raise "Missing comparison for #{task['title']}" unless pairs.size == (task['matlab_preview'] ? 2 : 1)

  pairs.each_with_index do |pair, variant|
    preview = task[variant.zero? ? "preview" : "matlab_preview"]
    images = pair.css("img")
    paths = images.map { |image| image["src"] }
    valid = (2..3).cover?(images.size) && paths.uniq == paths && images.none? { |img| img["alt"].to_s.empty? }
    raise "Incomplete comparison for #{task['title']}" unless valid && pair["href"] == paths.last
    if (baseline = preview&.fetch("baseline", nil))
      expected_baseline = "#{config['baseurl']}#{baseline}"
      raise "Missing enlarged comparison for #{task['title']}" unless paths.size == 3 && paths[1] == expected_baseline
    end
    in_guide = guide.css("main a.pair").find { |link| link.css("img").map { |img| img["src"] } == paths }
    raise "Catalogue and guide disagree for #{task['title']}" unless in_guide
    [pair, in_guide].each do |link|
      if (labels = preview&.fetch("thumbnail_labels", nil))
        valid_labels = baseline && labels.size == 3 && labels == link.css("span").map { |span| span.text.strip }
        raise "Incorrect thumbnail labels for #{task['title']}" unless valid_labels && link.css("img[hidden]").empty?
      elsif baseline
        raise "Expected a hidden baseline for #{task['title']}" unless link.css("img")[1].key?("hidden")
      end
    end
    if (volume = preview&.fetch("volume", nil))
      range = volume["continuous_range"]
      if range && !(range.size == 2 && range.all? { |n| n.is_a?(Numeric) && n.finite? } && range.first < range.last)
        raise "Invalid continuous range for #{task['title']}"
      end
      language = task["matlab_preview"] ? %w[-python -matlab][variant] : ""
      id = "#{task['anchor']}#{language}-3d"
      [pair, in_guide].each do |link|
        raise "Missing 3D view for #{id}" unless link["id"] == id && link.key?("data-volume")
        raise "Incorrect display scale for #{id}" unless link["data-range"] == range&.join(",")
        link.css("img").each_with_index do |image, i|
          shape = volume.fetch(i.zero? ? "input" : "result")
          source = image["src"].sub(/\.png\z/, "-slices.png")
          unless shape.size == 3 && shape.all? { |n| n.is_a?(Integer) && n.positive? } &&
                 image["data-shape"] == shape.join(",") && image["data-slices"] == source
            raise "Incorrect volume metadata for #{source}"
          end
          x, y, z = shape
          channels = { source => 1 }
          if range
            scalar = image["src"].sub(/\.png\z/, "-continuous-slices.png")
            raise "Missing continuous volume for #{id}" unless image["data-continuous"] == scalar
            channels[scalar] = 8
          end
          channels.each do |path, bits|
            atlas = local_file.call(URI.join(base, path).to_s)
            width, height, depth, color = atlas.binread(10, 16).unpack("NNCC")
            columns, remainder = width.divmod(x)
            unless remainder.zero? && columns.positive? && height == y * (z.fdiv(columns)).ceil &&
                   depth == bits && color.zero?
              raise "Incorrect #{bits}-bit slice layout for #{shape} in #{path}"
            end
          end
        end
      end
      raise "Missing volume viewer" unless root.join("assets/js/volume.js").file?
    end
  end
end
tasks.each_value do |task|
  next unless task["script"]

  guide = document.call(root.join("algorithms/#{task['guide']}.html"))
  panel = guide.at_css("details[data-section='#{task['anchor']}']")
  raise "Missing code panel: #{task['title']}" unless panel
  languages = task["python_only"] ? %w[python] : %w[python matlab]
  languages.each do |lang|
    ext = lang == "python" ? "py" : "m"
    script = Pathname("../example/#{lang}/#{task['script']}.#{ext}")
    src = script.read.strip.gsub("https://raw.githubusercontent.com/GAIA-UNIL/G2S/master/browser/deploy/assets/",
                                 "#{base}browser/assets/")
    rendered = panel.at_css(".langcontent.#{lang} pre code")&.text&.strip
    raise "Stale or missing script: #{script}" unless rendered == src
    next unless task["image"]

    raise "Wrong training image: #{script}" unless src.include?("/assets/#{task['image']}.png")
    parameters = task.fetch("parameters").merge("s" => task.fetch("seed"))
    parameters.each do |flag, value|
      pattern = /["']-#{Regexp.escape(flag)}["'],\s*#{Regexp.escape(value.to_s)}(?=[,)])/
      raise "Wrong -#{flag} in #{script}" unless src.match?(pattern)
    end
  end
end

index = root.join("llms.txt").read
raise "Missing AI index title or links" unless index.start_with?("# G2S") && index.include?("## Simulation examples")
ai_links = index.scan(/^- \[.+?\]\(([^)]+)\)$/).flatten
ai_links.each do |url|
  raise "Invalid AI link: #{url}" unless url.start_with?(base)
  check_link.call(base, url)
end
raise "Missing Markdown guides in llms.txt" unless exports.positive? && ai_links.count { |link| link.end_with?(".md") } == exports
puts "Checked #{urls.size} pages, #{simulations.size} simulations, #{exports} Markdown guides and #{ai_links.size} llms.txt links."
