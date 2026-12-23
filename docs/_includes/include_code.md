{% assign task = site.data.simulations[include.id] %}
{% if task.image %}
<div class="sample" markdown="0">
  {% include grid-pair.html grid=task run=true %}
  <div>
    <h2 id="{{ task.anchor }}">{{ task.title }}</h2>
    <p>{{ task.summary }}</p>
    <p class="settings">{{ task.size }} × {{ task.size }} · {{ task.kind }} · Seed {{ task.seed }}<br>{% for setting in task.parameters %}{% unless forloop.first %} · {% endunless %}{% if setting[0] == 'n' %}{{ setting[1] }} neighbours{% else %}{{ setting[0] }} = {{ setting[1] }}{% endif %}{% endfor %}</p>
    <a class="example-link" href="{{ task.url | relative_url | escape }}">Run {{ task.method }} on {{ task.image }} →</a>
    {% if task.method == 'QS' %}<small>Runs on your device and can take several minutes.</small>{% endif %}
  </div>
</div>
{% elsif task.preview %}
{% include simulation-intro.html task=task %}
{% else %}
{{ task.summary }}
{% endif %}

<details class="example-code{% if task.image %} featured-code{% endif %}" data-section="{{ task.anchor }}" markdown="1">
<summary markdown="0">Run {% if task.image %}this example {% endif %}in {% if task.python_only %}Python{% else %}Python or MATLAB{% endif %}</summary>

[Start a G2S server]({{ '/runTheServer.html' | relative_url }}). {% if task.image %}Both scripts load [{{ task.image }}.png]({{ '/browser/assets/' | append: task.image | append: '.png' | relative_url }}). {{ task.check }}{% endif %}

{% if task.python_only %}
<div class="tab code single" markdown="0"><img src="{{ '/assets/images/Python.svg' | relative_url }}" alt="">Python only</div>
{% else %}
{% include selector.html kind="code" %}
{% endif %}
{% assign asset_root = '/browser/assets/' | absolute_url %}
{% assign source_root = 'https://raw.githubusercontent.com/GAIA-UNIL/G2S/master/browser/deploy/assets/' %}
{% assign py_path = 'example/python/' | append: task.script | append: '.py' %}
{% capture py_code %}{% include_relative {{ py_path }} %}{% endcapture %}
<div class="langcontent code python{% unless task.python_only %} interface{% endunless %}">

```python
{{ py_code | replace: source_root, asset_root | strip }}
```

</div>
{% unless task.python_only %}
{% assign mat_path = 'example/matlab/' | append: task.script | append: '.m' %}
{% capture mat_code %}{% include_relative {{ mat_path }} %}{% endcapture %}
<div class="langcontent code interface matlab">

```matlab
{{ mat_code | replace: source_root, asset_root | strip }}
```

</div>
{% endunless %}
</details>
