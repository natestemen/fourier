import Fourier.CordicRange

/-!
# Preparing the two vectoring coordinates and public angle words

The two restoring roots append to the same Boolean tape. Padding, wiring
public integer constants and reusing the first root do not append gates.
The guard bounds cover arbitrary radicands and take no probability promise.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Signed Compare

variable {n k j m l : ℕ}

/-- Embed an unsigned register in a signed word with l extra magnitude bits. -/
def widen (z : Fin m) (u : Word j m) (l : ℕ) : Word (j+l+1) m :=
  Fin.snoc (α := fun _ => Fin m) (Fin.append u (fun _ : Fin l => z)) z

theorem get_widen (p : Program n k) (z : Fin (n+k)) (u : Word j (n+k)) (l : ℕ)
    (v : Bits n) (h0 : p.values v z = false) :
    get p (widen z u l) v = (read p u v : ℤ) := by
  have e : (p.values v ∘ widen z u l) ∘ Fin.castSucc =
      p.values v ∘ Fin.append u (fun _ : Fin l => z) := by
    funext i
    simp [widen]
  rw [Signed.get,Signed.val,e]
  change (read p (Fin.append u (fun _ : Fin l => z)) v : ℤ) - _ = _
  rw [read_append,read_zeros _ _ _ h0]
  simp [widen,h0]

theorem get_zeros (p : Program n k) (z : Fin (n+k)) (v : Bits n)
    (h0 : p.values v z = false) (l : ℕ) :
    get p (fun _ : Fin (l+1) => z) v = 0 := by
  rw [Signed.get,Signed.code]
  change (read p (fun _ : Fin (l+1) => z) v : ℤ) - 2^(l+1)*(p.values v z).toNat = _
  rw [read_zeros _ _ _ h0,h0]
  simp

/-- Little-endian public integer using references to the constant wires. -/
def literal (z one : Fin m) : (w : ℕ) → ℕ → Word w m
  | 0, _ => Fin.elim0
  | w+1, a => push (if a%2 = 1 then one else z) (literal z one w (a/2))

theorem read_literal (p : Program n k) (z one : Fin (n+k)) (v : Bits n)
    (h0 : p.values v z = false) (h1 : p.values v one = true) (w a : ℕ) (ha : a < 2^w) :
    read p (literal z one w a) v = a := by
  induction w generalizing a with
  | zero =>
    have : a = 0 := by simpa using ha
    subst a
    rfl
  | succ w ih =>
    rw [pow_succ] at ha
    rw [literal,read_push,ih _ (by omega)]
    split <;> simp [h0,h1] <;> omega

def positive (z one : Fin m) (w a : ℕ) : Word (w+1) m :=
  widen z (literal z one w a) 0

theorem get_positive (p : Program n k) (z one : Fin (n+k)) (v : Bits n)
    (h0 : p.values v z = false) (h1 : p.values v one = true) (w a : ℕ) (ha : a < 2^w) :
    get p (positive z one w a) v = a := by
  rw [positive,get_widen _ _ _ _ _ h0,read_literal _ _ _ _ h0 h1 _ _ ha]

def pairSize (k j g : ℕ) := Root.size (Root.size k (j+g)) (j+g)

theorem pair_ge (k j g : ℕ) : k ≤ pairSize k j g :=
  (Root.size_ge k (j+g)).trans (Root.size_ge _ _)

theorem pair_size (k j g : ℕ) :
    pairSize k j g = k + 16*(j+g)^2 + 18*(j+g) := by
  rw [pairSize,Root.size_exact,Root.size_exact]
  ring

variable (p : Program n k) (z one : Fin (n+k)) (A B : Word (2*j) (n+k)) (g : ℕ)

def firstRoot : Root.State n (Root.size k (j+g)) (j+g) :=
  Root.root p z one (j+g) (Root.expanded z A g)

def secondRoot : Root.State n (pairSize k j g) (j+g) :=
  let h := Root.size_ge k (j+g)
  firstRoot (firstRoot p z one A g).tape (lift h z) (lift h one) (lift h ∘ B) g

def prepare : Registers n (pairSize k j g) (j+g+4) (g+2) :=
  let s := firstRoot p z one A g
  let t := secondRoot p z one A B g
  let w := lift (pair_ge k j g) z
  ⟨t.tape,widen w (lift (Root.size_ge _ (j+g)) ∘ s.root) 4,
    widen w t.root 4, fun _ => w⟩

theorem first_keeps : Keeps p (firstRoot p z one A g).tape := Root.keeps _ _ _ _
theorem second_keeps :
    Keeps (firstRoot p z one A g).tape (secondRoot p z one A B g).tape :=
  Root.keeps _ _ _ _

theorem prepare_keeps : Keeps p (prepare p z one A B g).tape :=
  (first_keeps p z one A g).trans (second_keeps p z one A B g) (Root.size_ge _ _)

theorem prepare_cost :
    (prepare p z one A B g).tape.cost = p.cost + 84*(j+g)^2 + 88*(j+g) := by
  unfold prepare secondRoot firstRoot
  dsimp only
  erw [Root.cost,Root.cost]
  ring

def start (g x y : ℕ) : Point :=
  ⟨Nat.sqrt (2^(2*g)*x),Nat.sqrt (2^(2*g)*y),0⟩

variable (v : Bits n) (h0 : p.values v z = false) (h1 : p.values v one = true)

include h0 h1 in
theorem prepared :
    (prepare p z one A B g).point v = start g (read p A v) (read p B v) := by
  let s := firstRoot p z one A g
  let t := secondRoot p z one A B g
  let h := Root.size_ge k (j+g)
  let r := Root.size_ge (Root.size k (j+g)) (j+g)
  let w := lift (pair_ge k j g) z
  have h0' : t.tape.values v w = false := ((prepare_keeps p z one A B g).use _ v z).trans h0
  have keep := first_keeps p z one A g
  have q₁ : read s.tape s.root v = Nat.sqrt (2^(2*g)*read p A v) :=
    Root.scaled z one p A g v h0 h1
  have q₂ := Root.scaled (lift h z) (lift h one) s.tape (lift h ∘ B) g v
    ((keep.use h v z).trans h0) ((keep.use h v one).trans h1)
  change read t.tape t.root v = Nat.sqrt (2^(2*g)*read (firstRoot p z one A g).tape
    (lift h ∘ B) v) at q₂
  rw [keep.read] at q₂
  have q₁' : read t.tape (lift r ∘ s.root) v = _ :=
    ((second_keeps p z one A B g).read r v s.root).trans q₁
  change Point.mk (get t.tape (widen w (lift r ∘ s.root) 4) v)
    (get t.tape (widen w t.root 4) v) (get t.tape (fun _ : Fin (g+2+1) => w) v) = _
  rw [get_widen _ _ _ _ _ h0',get_widen _ _ _ _ _ h0',get_zeros _ _ _ h0',q₁',q₂]
  rfl

include h0 in
theorem prepare_radius : radius ((prepare p z one A B g).point v) < 2^(j+g) := by
  let s := firstRoot p z one A g
  let t := secondRoot p z one A B g
  let r := Root.size_ge (Root.size k (j+g)) (j+g)
  let w := lift (pair_ge k j g) z
  have h0' : t.tape.values v w = false := ((prepare_keeps p z one A B g).use _ v z).trans h0
  have small (u : Word (j+g) (n+pairSize k j g)) :
      |get t.tape (widen w u 4) v| < 2^(j+g) := by
    rw [get_widen _ _ _ _ _ h0',abs_of_nonneg (by positivity)]
    have h : read t.tape u v < 2^(j+g) := value_lt _
    exact_mod_cast h
  exact max_lt (small (lift r ∘ s.root)) (small t.root)

def constants (z one : Fin m) (g : ℕ) (c : ℕ → ℕ) (d : ℕ) : Word (g+2+1) m :=
  positive z one (g+2) (c d)

def Envelope (g : ℕ) (c : ℕ → ℕ) := ∀ d, (c d : ℤ) ≤ 2^g / 2^d + 1

variable (c : ℕ → ℕ) (r : ℕ)

theorem fits_coefficient (hc : Envelope g c) (d : ℕ) : c d < 2^(g+2) := by
  have h := hc d
  have hle : (2:ℤ)^g / 2^d ≤ 2^g := Int.ediv_le_self _ (by positivity)
  have hp : 0 < (2:ℤ)^g := by positivity
  have hx : (c d : ℤ) < 2^(g+2) := by rw [pow_add]; norm_num; omega
  exact_mod_cast hx

def vectors : Registers n (size (pairSize k j g) (j+g+4) (g+2) r) (j+g+4) (g+2) :=
  let h := pair_ge k j g
  build (prepare p z one A B g) (constants (lift h z) (lift h one) g c) r

theorem vectors_keeps : Keeps p (vectors p z one A B g c r).tape :=
  (prepare_keeps p z one A B g).trans (build_keeps _ _ _) (pair_ge _ _ _)

theorem vectors_cost : (vectors p z one A B g c r).tape.cost =
    p.cost + 84*(j+g)^2 + 88*(j+g) + r*lineCost (j+g+4) (g+2) := by
  rw [vectors,build_cost,prepare_cost]

include h0 h1 in
theorem vectors_correct (hr : (r:ℤ) ≤ 2^g) (hc : Envelope g c) :
    (vectors p z one A B g c r).point v =
      run (start g (read p A v) (read p B v)) (fun d => (c d:ℤ)) r := by
  let s := prepare p z one A B g
  let h := pair_ge k j g
  let cs := constants (lift h z) (lift h one) g c
  have hp : s.point v = start g (read p A v) (read p B v) := prepared p z one A B g v h0 h1
  have keep : Keeps p s.tape := prepare_keeps p z one A B g
  have ec : (fun d => get s.tape (cs d) v) = (fun d => (c d:ℤ)) := by
    funext d
    exact get_positive _ _ _ _ ((keep.use h v z).trans h0) ((keep.use h v one).trans h1) _
      _ (fits_coefficient g c hc d)
  have bounds : 6*(radius (s.point v) + r) < 2^(j+g+4) := by
    have r0 : radius (s.point v) < 2^(j+g) := prepare_radius p z one A B g v h0
    have hi : (2:ℤ)^g ≤ 2^(j+g) := pow_le_pow_right₀ (by norm_num) (by omega)
    rw [pow_add _ (j+g)]
    norm_num
    omega
  have angle : |(s.point v).a| + 2*(2:ℤ)^g + r < 2^(g+2) := by
    rw [hp,pow_add]
    have : 0 < (2:ℤ)^g := by positivity
    norm_num [start]
    omega
  have eh : ∀ d, d < r → |get s.tape (cs d) v| ≤ (2:ℤ)^g / 2^d + 1 := by
    intro d _
    have ee : get s.tape (cs d) v = (c d:ℤ) := congrFun ec d
    rw [ee,abs_of_nonneg (by positivity)]
    exact hc d
  have e := build_correct s cs r v (safe (by positivity : 0 ≤ (2:ℤ)^g) bounds angle eh)
  rw [hp,ec] at e
  exact e

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
