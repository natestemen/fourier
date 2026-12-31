import Fourier.StaircaseDirectCost

/-!
# A leaf of the exchange recursion, in both directions

This case has fixed public subinterval lengths and a coherent enable.
The caller supplies the tableau tape, the retained enable, and the
classical execution producing the word. The word, number of slots,
error and additional quantum storage are determined here.
-/

noncomputable section
namespace Fourier.Staircase.Switch.Bank
open CliffordT Synthesis Young Young.Cut

variable {m n p r N a x y : ℕ} (K : Routine) (c : Fin r) (h : a+(x+y) ≤ N)
    {P : Machine.Program} {rates : Rates} {time : ℕ}

def panel (u : Bits r) := if u c then Benes.put a h (exchange x y) else 1

variable {A B : Point m (wires n (precision m p) r N)}
    {spec : Requests m (wires n (precision m p) r N)}

def PanelImage (A B : Point m (wires n (precision m p) r N)) : Prop :=
  ∃ v : Logical m → Values r N, (∀ ξ, A.view ξ = encode n (precision m p) (v ξ)) ∧
    ∀ ξ, B.view ξ = encode n (precision m p) (act (panel c h) (v ξ))

theorem images_of_panel (data : PanelImage c h A B) :
    Nonempty (Images n (precision m p) (direct c a x y h) A B) := by
  obtain ⟨v,i,o⟩ := data
  have eq : product (direct c a x y h) = panel c h := funext fun u => direct_eq c u h
  refine ⟨⟨v,i,?_⟩⟩
  rw [eq]
  exact o

abbrev directWord (n m p : ℕ) := program n (precision m p) K (direct c a x y h)

theorem direct_body (cap : N ≤ n) (back : Bool)
    (image : if back then PanelImage c h B A else PanelImage c h A B)
    (run : Machine.Run P A.pc B.pc
      ((if back then reverse (directWord K c h n m p) else directWord K c h n m p).map
        Machine.token) time) :
    Body P spec p ((m+1)^2) A B [] (directWord K c h n m p).length time (x*y) 0 := by
  have last := Body.done (P := P) (spec := spec) (p := p) (r := (m+1)^2) B
  cases back
  · obtain ⟨i⟩ := images_of_panel c h (A := A) (B := B) (by simpa using image)
    have e := piece n K _ cap i run last
    rw [direct_length] at e
    exact e
  · obtain ⟨i⟩ := images_of_panel c h (A := B) (B := A) (by simpa using image)
    have e := uncompute n K _ cap i run last
    rw [direct_length] at e
    exact e

theorem direct_expansion (cap : N ≤ n) (ambient : n ≤ 2*m)
    (pos : 1 ≤ x+y) (width : x+y ≤ m) (small : (x+y)^8 ≤ N^3 ∨ x+y < M)
    (g : leafFactor x y N * (gateFactor K : ℝ) ≤ rates.gates) (s : (spaceFactor : ℝ) ≤ rates.space)
    (slots : 2 ≤ rates.slotDegree)
    (back : Bool) (image : if back then PanelImage c h B A else PanelImage c h A B)
    (run : Machine.Run P A.pc B.pc
      ((if back then reverse (directWord K c h n m p) else directWord K c h n m p).map
        Machine.token) time)
    (price : (time : ℝ) ≤ (exchangeCall x y N).work *
      (rates.time * ((sizeBits m + p : ℕ) : ℝ)^rates.degree)) :
    Expansion P rates spec p (exchangeCall x y N) A B (tapeSize n m p) := by
  have fits : FitsCalls (exchangeCall x y N) [] := ⟨[],List.nil_sublist _,List.Perm.refl _⟩
  have ok : x*y ≤ (m+1)^2 := by rw [sq]; exact Nat.mul_le_mul (by omega) (by omega)
  exact ⟨[],_,time,_,x*y,(m+1)^2,0,fits,direct_cost K c h pos small ambient g s price,
    rfl,ok,Nat.one_le_iff_ne_zero.mpr (by positivity),Nat.pow_le_pow_right (by omega) slots,
    direct_body K c h cap back image run⟩

end Fourier.Staircase.Switch.Bank
