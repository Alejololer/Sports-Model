import requests
from bs4 import BeautifulSoup
from datetime import datetime

FOOTBALL_KEYWORDS = [
    'ligapro', 'liga pro', 'ldu', 'liga de quito', 'emelec', 'barcelona sc',
    'independiente del valle', 'idv', 'aucas', 'delfin', 'delfín',
    'el nacional', 'mushuc runa', 'macara', 'macará', 'orense', 'cumbaya',
    'guayaquil city', 'imbabura', 'universidad católica', 'universidad catolica',
    'deportivo cuenca', 'libertad loja', 'libertad', 'tecnico universitario', 'técnico universitario',
    'leones del norte', 'leones', 'manta fc', 'manta f.c.',
    'serie a', 'ecuador futbol', 'ecuador fútbol', 'fútbol ecuatoriano',
    'campeonato ecuatoriano', 'primera división', 'liga ecuatoriana',
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def _is_football_relevant(text):
    t = text.lower()
    return any(kw in t for kw in FOOTBALL_KEYWORDS)


class StudioFutbolScraper:
    BASE_URL = "https://studiofutbol.com.ec/"

    def scrape_latest_news(self, max_articles=10):
        try:
            r = requests.get(self.BASE_URL, headers=HEADERS, timeout=15)
            r.raise_for_status()
            r.encoding = 'utf-8'
            soup = BeautifulSoup(r.text, 'lxml')
            articles = []
            seen_titles = set()

            nodes = soup.find_all('article') or []
            candidates = nodes if nodes else soup.select('h3 a')

            for node in candidates:
                if len(articles) >= max_articles:
                    break
                
                if node.name == 'a' and node.parent.name == 'h3':
                    title_elem = node
                    link_elem = node
                else:
                    title_elem = node.find(['h2', 'h3']) if hasattr(node, 'find') else node
                    link_elem = node.find('a') if hasattr(node, 'find') else node
                    
                if not title_elem:
                    continue
                title = title_elem.get_text(strip=True)
                url = (link_elem.get('href', '') if link_elem else '')
                if title and title not in seen_titles and _is_football_relevant(title):
                    seen_titles.add(title)
                    articles.append({"title": title, "url": url, "source": "studiofutbol"})

            return articles
        except Exception as e:
            print(f"StudioFutbol scrape error: {e}")
            return []


class ElUniversoScraper:
    BASE_URL = "https://www.eluniverso.com/deportes/futbol/"

    def scrape_latest_news(self, max_articles=10):
        try:
            r = requests.get(self.BASE_URL, headers=HEADERS, timeout=15)
            r.raise_for_status()
            r.encoding = 'utf-8'
            soup = BeautifulSoup(r.text, 'lxml')

            articles = []
            seen = set()
            for a in soup.find_all('a', href=True):
                href = a.get('href', '')
                text = a.get_text(strip=True)
                if (
                    len(text) > 25
                    and '/deportes/' in href
                    and text not in seen
                    and _is_football_relevant(text)
                ):
                    seen.add(text)
                    articles.append({
                        "title": text,
                        "url": href if href.startswith('http') else f"https://www.eluniverso.com{href}",
                        "source": "eluniverso",
                    })
                    if len(articles) >= max_articles:
                        break

            return articles
        except Exception as e:
            print(f"El Universo scrape error: {e}")
            return []


class ElComercioScraper:
    # Sports-specific RSS is more reliable than the general feed
    RSS_URLS = [
        "https://www.elcomercio.com/deportes/futbol/feed/",
        "https://www.elcomercio.com/deportes/feed/",
        "https://www.elcomercio.com/feed/",
    ]

    def scrape_latest_news(self, max_articles=10):
        for rss_url in self.RSS_URLS:
            try:
                r = requests.get(rss_url, headers=HEADERS, timeout=15)
                r.raise_for_status()
                soup = BeautifulSoup(r.content, 'xml')
                items = soup.find_all('item')
                if not items:
                    continue

                articles = []
                for item in items:
                    title_tag = item.find('title')
                    link_tag = item.find('link')
                    category_tag = item.find('category')
                    if not title_tag:
                        continue
                    title = title_tag.get_text(strip=True)
                    category = category_tag.get_text(strip=True).lower() if category_tag else ''
                    if 'deporte' not in category and not _is_football_relevant(title):
                        continue
                    articles.append({
                        "title": title,
                        "url": link_tag.get_text(strip=True) if link_tag else '',
                        "source": "elcomercio",
                    })
                    if len(articles) >= max_articles:
                        break

                if articles:
                    return articles
            except Exception as e:
                print(f"El Comercio ({rss_url}) error: {e}")
                continue
        return []


def scrape_all_sources(max_per_source=8):
    """Aggregate football news from all three sources."""
    all_articles = []
    for scraper_cls in [StudioFutbolScraper, ElUniversoScraper, ElComercioScraper]:
        scraper = scraper_cls()
        articles = scraper.scrape_latest_news(max_articles=max_per_source)
        all_articles.extend(articles)
        print(f"{scraper_cls.__name__}: {len(articles)} articles")
    return all_articles


if __name__ == "__main__":
    import json
    articles = scrape_all_sources()
    print(f"\nTotal: {len(articles)} articles")
    for a in articles:
        print(f"[{a['source']}] {a['title'][:80]}")
